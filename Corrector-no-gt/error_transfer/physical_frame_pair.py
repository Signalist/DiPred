"""Pair physical frame-order and neighborhood-readout experiments on identical histories."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from flow import Native, sha
from . import boundary_time_corrector as boundary
from . import neighbor_frame_corrector as neighbor
from .parent_error_state import STEPS
from .simple_res_dynamics import SCALE

KEYS = ["condition", "file", "origin", "t"]
METRICS = ["mse", "baseline", "within", "baseline_within", "change", "change_base"]
PERIODS = ((21,40), (21,200), (161,200))


def rows_for(family):
    jobs=[]
    if family=="boundary":
        seed=42
        for width,arms in ((12,boundary.ARMS),(24,("ordered","reversed_parent"))):
            for arm in arms:
                name=f"{boundary.TAG}_{arm}_{seed}_w{width}"
                location=boundary.R/f"{name}.csv.gz"
                jobs.append((width,seed,arm,"dev",location,boundary.checkpoint_paths(arm,seed,width)))
    else:
        for seed in (42,7):
            for arm in neighbor.ARMS:
                for role in ("fit","dev"):
                    actions=("normal","center","uniform","reverse") if role=="dev" and arm=="prior_frame" else ("normal",)
                    for action in actions:
                        label=arm if action=="normal" else f"{arm}@{action}"
                        name=f"{neighbor.TAG}_{arm}_{seed}_w12_{role}_{action}"
                        jobs.append((12,seed,label,role,neighbor.R/f"{name}.csv.gz",neighbor.paths(arm,seed,12)))
    return jobs


def gain(value, reference):
    return 100*(1-value/reference)


def file_bootstrap(table):
    rng=np.random.default_rng(1105)
    values=[]
    for _,group in table.groupby(level=0):
        x=group[["mse_candidate","mse"]].to_numpy()
        values.append(x[rng.integers(0,len(x),size=(10000,len(x)))].mean(axis=1))
    m,b=np.mean(values,axis=0).T
    return np.percentile(gain(m,b),[2.5,97.5])


def summarize(family):
    references={}
    candidate="ordered" if family=="boundary" else "prior_frame"
    root=boundary.R
    tag=boundary.TAG if family=="boundary" else neighbor.TAG
    meta=[]
    for width,seed,arm,role,file,weights in rows_for(family):
        frame=pd.read_csv(file)
        assert len(frame)==(216 if role=="dev" else 1656)
        assert not frame.duplicated(KEYS).any()
        assert frame.weight_sha256.unique().tolist()==[sha(weights[0])]
        best,check=(torch.load(p,map_location="cpu") for p in weights[:2])
        params=best["config"]["params"]
        assert best["config"]==check["config"]
        assert check["step"]==STEPS and check["optimizer"]["state"]
        assert best["config"]["schedule"]
        code_name="source" if family=="boundary" else "code"
        module=boundary if family=="boundary" else neighbor
        assert best["config"][code_name]==sha(Path(module.__file__))
        assert best["step"]==min(check["curve"],key=lambda v:v["mse"])["step"]
        assert np.isfinite(frame[METRICS]).to_numpy().all()
        references.setdefault((width,seed,role),{})[arm]=frame[KEYS+METRICS]
        meta.append(dict(width=width,seed=seed,arm=arm,role=role,parameters=params,
                         checkpoint_bytes=weights[0].stat().st_size,seconds=check["seconds"],
                         schedule=check["config"]["schedule"],selected_step=best["step"]))
    for _,z in pd.DataFrame(meta).groupby(["width","seed","role"]):
        assert z.parameters.nunique()==z.schedule.nunique()==1
    summaries,boot_files=[],[]
    for (width,seed,role), arms in references.items():
        for arm,frame in arms.items():
            joined=frame.merge(arms[candidate],on=KEYS,suffixes=("","_candidate"),validate="one_to_one")
            assert len(joined)==len(frame)==len(arms[candidate])
            for metric in ("baseline","baseline_within","change_base"):
                assert np.array_equal(joined[metric],joined[metric+"_candidate"])
            for lo,hi in PERIODS:
                sub=joined[(joined.t>=lo-1)&(joined.t<hi)]
                cols=METRICS+[m+"_candidate" for m in METRICS]
                files=sub.groupby(["condition","file"])[cols].mean()
                if (lo,hi)==(21,200):
                    boot_files.append(files[["mse","mse_candidate"]].assign(width=width,role=role,arm=arm).reset_index())
                per_re=files.groupby(level=0).mean()
                for re,v in [("equal_Re",per_re.mean()),*per_re.iterrows()]:
                    summaries.append(dict(seed=seed,width=width,role=role,arm=arm,condition=re,lo=lo,hi=hi,
                        mse=SCALE**2*v.mse,gain_vs_reaching_pct=gain(v.mse,v.baseline),
                        candidate_vs_arm_pct=gain(v.mse_candidate,v.mse),
                        candidate_vs_arm_within_pp=100*(v.within-v.within_candidate)/v.baseline,
                        boundary_gain_vs_reaching_pct=gain(v.change,v.change_base),
                        candidate_vs_arm_boundary_pct=gain(v.change_candidate,v.change)))
    result=[]
    for (width,role,arm), group in pd.concat(boot_files).groupby(["width","role","arm"]):
        z=group.groupby(["condition","file"])[["mse","mse_candidate"]].mean()
        v=z.groupby(level=0).mean().mean()
        lo,hi=file_bootstrap(z)
        result.append(dict(width=width,role=role,arm=arm,gain_pct=gain(v.mse_candidate,v.mse),p025=lo,p975=hi,
                           files=len(z),better=int((z.mse_candidate<z.mse).sum()),seeds=len(group)//len(z)))
    summary=pd.DataFrame(summaries)
    summary.to_csv(root/f"{tag}_summary.csv",index=False)
    paired=pd.DataFrame(result)
    paired.to_csv(root/f"{tag}_paired.csv",index=False)
    pd.DataFrame(meta).to_csv(root/f"{tag}_runs.csv",index=False)
    print(paired.round(4).to_string(index=False),flush=True)


def audit_neighbor():
    native=Native()
    generator=torch.Generator(device="cuda").manual_seed(482)
    history=native.mean+native.std*torch.randn(1,2,20,32,64,device="cuda",generator=generator)*.1
    history.requires_grad_()
    field=torch.randn(1,3,20,8,16,device="cuda",generator=generator)
    assert torch.equal(neighbor.neighborhoods(field)[:,:,:,4],field)
    params=[]
    equal=[]
    for arm in neighbor.ARMS:
        model=neighbor.build(arm,42,12,native.std)
        params.append(sum(p.numel() for p in model.parameters()))
        labels=[]
        def trace(_,args):
            labels.append(int(args[1][0]))
        hook=native.net.net.register_forward_pre_hook(trace)
        try:
            result=neighbor.release(model,native,history)
        finally:
            hook.remove()
        assert labels==[99,66,33,0]
        equal.append(torch.equal(result.detach(),native(history.detach())))
    assert len(set(params))==1 and all(equal)
    best=neighbor.paths("prior_frame",42,12)[0]
    model=neighbor.build("prior_frame",42,12,native.std)
    model.load_state_dict(torch.load(best,map_location="cpu")["model"])
    labels=[]
    hook=native.net.net.register_forward_pre_hook(trace)
    try:
        first=neighbor.release(model,native,history)
        second=neighbor.release(model,native,first)
        grad,=torch.autograd.grad(second.square().mean(),first)
    finally:
        hook.remove()
    assert labels==[99,66,33,0]*2 and grad.isfinite().all() and grad.norm()>0
    out=dict(params=params,zero_head_matches_native=equal,denoising_labels=labels,
             second_window_gradient=float(grad.norm()),checkpoint_sha256=sha(best))
    (neighbor.R/f"{neighbor.TAG}_audit.json").write_text(json.dumps(out,indent=2)+"\n")
    print(out,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("task",choices=("boundary","neighbor","neighbor_audit"))
    args=parser.parse_args()
    if args.task=="neighbor_audit":
        audit_neighbor()
    else:
        summarize(args.task)
