"""Carry one observed-condition tangent through the four frozen denoisers."""
import argparse
import inspect
from pathlib import Path
from time import perf_counter

import torch

from acquire import fingerprint, save
from acquire_poitiers import CACHE, sha_file, write
from episode_data import Support
from history_basis import native_defaults
from latent_tangent_probe import STEPS, native_map
from matched_modality import ISSUE as SOURCE, paths, validate
from projected_phase import short_issues
from run_innovations import read_json
from state_data import CHECKPOINT, Native
from train_prefix import configure

ROOT=Path(__file__).resolve().parent
LOCK=ROOT/"issue_definition.json"
RECEIPT=ROOT/"issue_receipt.json"
NAMES=("aligned","mistimed","motion")


def normalize(a):
    return a/a.square().mean((1,2,3,4),keepdim=True).sqrt().clamp_min(1e-7)*.05


def directions(x,helper):
    e=short_issues(x,helper).unflatten(2,(3,4))
    e=e-e.mean(3,keepdim=True)
    motion=x[:,:,7:].diff(dim=2).unflatten(2,(3,4))
    motion=motion-motion.mean(3,keepdim=True)
    energy=lambda x:x.square().sum((1,3,4,5),keepdim=True)
    ratio=(energy(e)/energy(motion).clamp_min(1e-16)).sqrt()
    values={"aligned":e,"mistimed":e.roll(2,dims=3),"motion":motion*ratio}
    for other in values.values():
        torch.testing.assert_close(energy(e),energy(other),rtol=1e-5,atol=1e-7)
    return {key:normalize(torch.cat((torch.zeros_like(x[:,:,:8]),value.flatten(2,3)),2))
            for key,value in values.items()}


@torch.no_grad()
def conditioned_issue(native,x,p):
    """The primal is always the exact observed input and the original initial state."""
    z=(x-native.mean)/native.std
    v=p/native.std
    fw=torch.autograd.forward_ad
    with fw.dual_level():
        dual=fw.make_dual(z,v)
        b,d=fw.unpack_dual(native_map(native,dual,torch.zeros_like(z)))
        assert d is not None and d.isfinite().all() and b.isfinite().all()
    return b,d


def register(helper):
    source=Path(inspect.getfile(type(helper))).resolve()
    metadata=dict(data=sha_file(SOURCE),code=sha_file(__file__),protocol=sha_file(ROOT/"PROTOCOL.md"),
               backbone=sha_file(CHECKPOINT),native_code=sha_file(Path(inspect.getfile(Native))),
               native_map=sha_file(Path(inspect.getfile(native_map))),short_issues=sha_file(Path(inspect.getfile(short_issues))),
               helper=sha_file(source),helper_weights=sha_file(source.parent.parent/"history_state"/"history.pt"),
               helper_tree=sha_file(helper.ff.tree_path),steps=list(STEPS),arms=list(NAMES),
               uses_target=False,initial="registered zero-initialized primal",derivative="observed condition")
    if LOCK.exists():
        assert read_json(LOCK)==metadata
    else:
        write(LOCK,metadata)


def file_path():
    return CACHE / f"native-observed-condition-{sha_file(LOCK)[:20]}.pt"


@torch.no_grad()
def issue(smoke):
    configure()
    torch.set_num_threads(4)
    observed,_=paths()
    prior=validate(observed)
    packet=torch.load(observed,map_location="cpu",weights_only=False)
    partner=Support()
    register(partner)
    model=Native()
    native_defaults()
    x=packet["x"]
    target=packet["shared"]["native"]
    rows=packet["rows"]
    assert len(x)==len(rows)==prior["windows"]==64
    if smoke:
        ids=[next(j for j,r in enumerate(rows) if r["rate"]==rate) for rate in (1,2)]
    else:
        ids=list(range(len(x)))
    marks=[]
    h=model.net.net.register_forward_pre_hook(lambda _,args:marks.append(int(args[1][0])))
    data={k:[] for k in NAMES}
    primals=[]
    timing=[]
    reference_check=None
    for block in tuple(ids[j:j+4] for j in range(0,len(ids),4)):
        ob=x[block].cuda().contiguous()
        tangent=directions(ob,partner)
        expected=target[block].cuda()
        prim=[]
        for name in NAMES:
            marks.clear()
            torch.cuda.synchronize()
            begin=perf_counter()
            b,d=conditioned_issue(model,ob,tangent[name])
            torch.cuda.synchronize()
            elapsed=1000*(perf_counter()-begin)
            assert marks==list(STEPS)
            rmse=(b-expected).square().mean().sqrt().item()
            assert rmse<8e-5,(block,name,rmse)
            timing.append(dict(arm=name,windows=len(ob),batch_ms=elapsed,rmse=rmse,
                               max_abs=(b-expected).abs().max().item(),steps=marks.copy()))
            data[name].append(d.cpu())
            prim.append(b)
        assert all(torch.equal(prim[0],p) for p in prim[1:])
        primals.append(prim[0].cpu())
        if reference_check is None:
            marks.clear()
            w=tangent["aligned"]
            eps=.005
            c1=(ob+eps*w-model.mean)/model.std
            c0=(ob-eps*w-model.mean)/model.std
            finite=(native_map(model,c1,torch.zeros_like(c1))-native_map(model,c0,torch.zeros_like(c0)))/(2*eps)
            assert marks==list(STEPS)*2
            j=data["aligned"][-1].cuda()
            relative=(finite-j).norm()/j.norm().clamp_min(1e-9)
            assert relative.item()<.045,relative.item()
            reference_check=dict(windows=len(ob),eps=eps,relative_l2=relative.item(),additional_denoises=8*len(ob),
                                 tangent_rms=j.square().mean().sqrt().item())
    h.remove()
    if smoke:
        write(ROOT/"smoke.json",dict(definition=sha_file(LOCK),windows=len(ids),checks=timing,finite_difference=reference_check))
        print("smoke",reference_check,flush=True)
        return
    artifact=file_path()
    save(dict(fields={k:torch.cat(v) for k,v in data.items()},primal=torch.cat(primals),
              rows=rows,observations=[fingerprint(o) for o in x]),artifact)
    write(RECEIPT,dict(definition=sha_file(LOCK),tensor=sha_file(artifact),windows=len(ids),timings=timing,
                       finite_difference=reference_check,denoises_per_window_and_variant=4,
                       replay_denoises=len(ids)*len(NAMES)*4,target_reads=0))
    print(len(ids),"issued",reference_check,flush=True)


def load_tangents():
    record=read_json(RECEIPT)
    assert record["definition"]==sha_file(LOCK) and record["tensor"]==sha_file(file_path())
    assert record["target_reads"]==0 and record["denoises_per_window_and_variant"]==4
    return torch.load(file_path(),map_location="cpu",weights_only=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke",action="store_true")
    issue(p.parse_args().smoke)


if __name__=="__main__":
    main()
