"""Single-path release with a versioned frozen-baseline cache."""
from types import SimpleNamespace
from typing import NamedTuple

import torch

from research.corrector.run import sha
from research.corrector_incremental_factorial.core import load_head
from research.corrector_incremental_structure.model import inputs, residual
from research.corrector_remaining_residual_transfer.publication import load_publisher as load_previous
from research.corrector_remaining_residual_transfer.publication import timing
from research.corrector_residual_feedback.data import LABELS, guard, write_tensor
from research.corrector_residual_feedback.model import base
from research.corrector_simple_baseline.fit import table
from research.corrector_spacetime_optimization.fit import config_hash
from research.corrector_window_study.data import read_json, tensor_sha

from .references import materialize_norm
from .run import OUT, STRUCTURE


class BaselineCache(NamedTuple):
    version: str
    issue: int
    target: tuple
    native: torch.Tensor
    s3: torch.Tensor
    i0: torch.Tensor


class Release(NamedTuple):
    forecast: torch.Tensor
    baseline: BaselineCache
    weights: tuple = ()


class Publisher:
    def __init__(self,native,i0,i0_scale,norm,scale,version,head=None,cfg=None,weights=()):
        self.native,self.i0,self.i0_scale=native,i0,i0_scale
        self.norm,self.scale,self.version=norm,scale,version
        self.head,self.cfg=head,cfg
        self.weights=weights
        for model in (native.backbone,native.s3,i0,head):
            if model is not None:
                model.eval().requires_grad_(False)

    def build_baseline(self,observed,issue):
        native=self.native.native(observed)
        design=base(observed,native,self.native.norm)
        s3=self.native.correct(design)
        feature=torch.cat((design,(s3/self.i0_scale).float()),dim=1)
        i0=self.i0(feature).double()*self.i0_scale
        # The same physical addition order is used by offline stage replay.
        i0=(s3.double()+i0)-s3.double()
        return BaselineCache(self.version,issue,(issue,issue+20),native,s3,i0)

    def features(self,observed,current,previous):
        x=base(observed,current.native,self.norm)
        view=SimpleNamespace(base=x,s3=current.s3.double(),current=current.s3.double()+current.i0,
                             scale=self.scale)
        if previous is not None:
            view.true=observed.double()-previous.native.double()
            view.historical=previous.s3.double()
            view.past_i0=previous.i0
        return view

    @torch.inference_mode()
    def issue(self,observed,issue,previous=None,earlier=None):
        if tuple(observed.shape)!=(1,2,20,32,64) or observed.dtype!=torch.float32:
            raise ValueError("Expected one FP32 [1,2,20,32,64] observed window.")
        if previous is not None:
            if previous.version!=self.version or previous.issue!=issue-20 or previous.target!=(issue-20,issue):
                raise ValueError("The cache version or target window does not match this issue.")
            if earlier is not None:
                raise ValueError("Provide either an existing cache or the earlier observation.")
        if earlier is not None and self.head is not None and self.cfg["history"]:
            previous=self.build_baseline(earlier,issue-20)
        current=self.build_baseline(observed,issue)
        corrected=current.s3.double()+current.i0
        if self.head is not None and (not self.cfg["history"] or previous is not None):
            view=self.features(observed,current,previous)
            ix=slice(None)
            corrected=residual(view,ix,self.cfg,self.head(inputs(view,ix,self.cfg)))
        return Release(current.native.double()+corrected,current,self.weights)


def save_release(path,release):
    baseline=release.baseline
    evidence={k:v.cpu() if isinstance(v,torch.Tensor) else v for k,v in baseline._asdict().items()}
    evidence["weight_sha256"]=dict(release.weights)
    evidence["digests"]={k:tensor_sha(evidence[k]) for k in ("native","s3","i0")}
    write_tensor(path,dict(base=evidence,forecast=release.forecast.cpu()))


def load_cache(path,device):
    stored=torch.load(path,map_location=device,weights_only=True)["base"]
    names=("native","s3","i0")
    if any(tensor_sha(stored[name])!=stored["digests"][name] for name in names):
        raise ValueError("A cached reference field failed its digest check.")
    if stored["weight_sha256"] and config_hash(stored["weight_sha256"])!=stored["version"]:
        raise ValueError("The reference weights do not match the cache version.")
    return BaselineCache(*(stored[name] for name in BaselineCache._fields))


def load_publisher(arm="B",policy="final",native=None):
    frozen=guard(OUT)
    reference=read_json(OUT/"reference_plan.json")
    if policy not in ("final","selected"):
        raise ValueError("Choose final or selected.")
    if native is None:
        native=load_previous("S3").native_model
    device=next(native.backbone.parameters()).device
    path=STRUCTURE/"temporal_basis.pt"
    assert sha(path)==frozen["basis_sha256"]
    basis=torch.load(path,map_location="cpu",weights_only=True)
    i0=reference["i0"]
    head_i0=load_head(i0,i0["final"],basis,device)
    parents=read_json(OUT/"main_lineage.json")["development"]
    weights=dict(native=frozen["backbone"]["packaged_checkpoint_sha256"],s3=parents["s3_sha256"],
                 i0=i0["final"]["sha256"])
    version=config_hash(weights)
    head,cfg=None,None
    if arm!="B":
        if "_shuffle" in arm:
            raise ValueError("Shuffled training is reserved for controls.")
        record=frozen["models"][arm]
        head=load_head(record,record[policy],basis,device)
        cfg=record["config"]["model"]
    norm=materialize_norm(frozen["normalization"],torch.empty((),device=device,dtype=torch.float32))
    return Publisher(native,head_i0,i0["config"]["scale"],norm,frozen["scale"],version,head,cfg,tuple(weights.items()))


@torch.inference_mode()
def audit_publication(assessor):
    from research.corrector_history_free_refinement.deploy import Publisher as Native
    from research.corrector_incremental_structure.teachers import full_teacher

    study=assessor.study
    view,outputs=assessor.example
    case=assessor.plan["case"]
    i,=[i for i,c in enumerate(view.data.cases) if (c["file"],c["start"])==(case["file"],case["start"])]
    ix=slice(i,i+1)
    data=view.data
    x,prior=data.x[ix],data.previous_x[ix]
    issue=data.cases[i]["issue_frame"]
    teacher,_=full_teacher(study,x.device)
    backbone=study.triplets.source.backbone
    native=Native(backbone,teacher,study.norm,study.cfg["external_rms"],study.scale)
    ordinary=load_publisher("B",native=native)
    cache=BaselineCache(ordinary.version,issue-20,(issue-20,issue),
                        data.previous_p[ix],view.historical[ix],view.past_i0[ix])
    baseline=ordinary.issue(x,issue)
    assert torch.equal(baseline.forecast,baseline.baseline.native.double()+
                       (baseline.baseline.s3.double()+baseline.baseline.i0))
    picked=assessor.frozen["selection"]
    names=dict.fromkeys(("B",picked["final"],picked["history"],picked["anchor"]))
    rows,proof=[],[]
    for name in names:
        system=load_publisher(name,native=native)
        modules=(system.native.backbone,system.native.s3,system.i0,system.head)
        assert all(not p.requires_grad for m in modules if m is not None for p in m.parameters())
        total=sum(p.numel() for m in modules if m is not None for p in m.parameters())
        head_params=sum(p.numel() for p in system.head.parameters()) if system.head is not None else 0
        modes={"end_to_end":lambda:system.issue(x,issue)}
        if system.head is not None and system.cfg["history"]:
            modes=dict(cached=lambda:system.issue(x,issue,previous=cache),
                       missing=lambda:system.issue(x,issue),
                       recompute=lambda:system.issue(x,issue,earlier=prior))
            bad=cache._replace(version="wrong")
            try:
                system.issue(x,issue,previous=bad)
            except ValueError:
                pass
            else:
                raise AssertionError("Invalid baseline cache accepted")
        for mode,fn in modes.items():
            labels=[]
            def hook(_,args):
                if len(labels)%4==0:
                    assert not torch.count_nonzero(args[0])
                labels.append(int(args[1].item()))
            handle=backbone.net.register_forward_pre_hook(hook)
            try:
                released=fn()
            finally:
                handle.remove()
            assert labels==LABELS*(2 if mode=="recompute" else 1)
            assert released.baseline.version==ordinary.version and released.baseline.target==(issue,issue+20)
            if mode=="missing":
                assert torch.equal(released.forecast,baseline.forecast)
            if mode in ("cached","end_to_end","missing"):
                key="B" if mode=="missing" else name
                expected=data.p[ix].double()+outputs[key][ix]
                assert float((released.forecast-expected).abs().max())<1e-6
            old=data.y
            try:
                data.y=torch.zeros_like(old)
                assert torch.equal(released.forecast,fn().forecast)
            finally:
                data.y=old
            size=sum(v.numel()*v.element_size() for v in released.baseline[3:])
            measured=timing(fn,x.device)
            rows.append(dict(arm=name,mode=mode,head_calls=(2 if system.cfg and system.cfg["zero_anchor"] else 1)
                             if head_params and mode!="missing" else 0,
                             parameters=total,trained_head_parameters=head_params,cache_bytes=size,
                             hardware=torch.cuda.get_device_name(x.device),repeat=21,warmup=5,
                             process_peak_bytes=torch.cuda.max_memory_allocated(x.device),
                             mse=float((old[ix].double()-released.forecast).square().mean()),**measured))
            proof.append(dict(arm=name,mode=mode,labels=labels,version=released.baseline.version,
                              weights=dict(released.weights),forecast_sha256=tensor_sha(released.forecast),future_invariant=True))
        if system.cfg and system.cfg["zero_anchor"]:
            v=system.features(x,baseline.baseline,None)
            z=system.head(inputs(v,slice(None),system.cfg,history_available=False))
            assert tensor_sha(z)==tensor_sha(torch.zeros_like(z))
            assert torch.equal(residual(v,slice(None),system.cfg,z),v.current)
    archive=study.cache/"verified_example_release.pt"
    save_release(archive,baseline)
    loaded=load_cache(archive,x.device)
    assert loaded[:3]==baseline.baseline[:3]
    assert all(torch.equal(a,b) for a,b in zip(loaded[3:],baseline.baseline[3:]))
    table(study.out/"inference_cost.csv",rows)
    return proof
