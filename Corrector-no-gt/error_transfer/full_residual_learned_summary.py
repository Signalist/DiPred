"""Compare state-estimator fitting and transfer, and check the adjoint of the actual training loss."""
import argparse
import hashlib
import json
import numpy as np
import pandas as pd
import torch
from .data import ROOT
from .full_residual_learned_tangent import MODES,ErrorEstimate,checkpoint,collect_banks,evaluate,response
from .full_residual_native_tangent import wave
from wake_audit.evaluate import configure


def audit(seed,native,bank):
    progress=None
    checks=[]
    for mode in MODES:
        p=checkpoint(mode,seed)
        best=torch.load(p,map_location="cpu")
        ck=torch.load(p.with_name(p.stem+"_resume.pt"),map_location="cpu")
        assert ck["step"]==ck["steps"] and ck["optimizer"]["state"] and ck["scheduler"]["last_epoch"]==ck["step"]
        assert ck["cuda_rng"] and len(ck["torch_rng"]) and ck["numpy_rng"]["bit_generator"]=="PCG64"
        assert all(hashlib.sha256((ROOT/k).read_bytes()).hexdigest()==v for k,v in best["code_sha256"].items())
        cases=[(v["source_ids"],v["ages"]) for v in ck["progress"]]
        if progress is None:
            progress=cases
        else:
            assert cases==progress
        assert best["step"]==min(ck["curve"],key=lambda row:row["source_held_mse"])["step"]
        checks.append(dict(mode=mode,selected_step=best["step"],training_steps=ck["step"],
                           deployed_sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    args,_,err,_=bank.get([0],[1])
    h=args[3].detach()
    q=wave(h).detach().requires_grad_()
    field=response(native,h,q,True)
    grad=torch.autograd.grad((field*err).sum(),q)[0]
    h=h.detach().requires_grad_()
    out=native.net.rollout.__wrapped__(native.net,(h-native.mean)/native.std,sign=0)*native.std+native.mean
    expected=torch.autograd.grad((out*wave(err)).sum(),h)[0]
    relative=float((grad-expected).norm()/expected.norm())
    assert relative<1e-4
    return dict(seed=seed,matched_training_cases=len(progress)*len(progress[0][0]),checkpoints=checks,
                reverse_through_tangent_vs_adjoint_relative=relative,
                shared_training_cache_source_windows=len(bank.meta)*10,shared_dev_cache_windows=24*10)


def run(seed):
    native,source,_=collect_banks()
    rows=[]
    for mode in MODES:
        ck=torch.load(checkpoint(mode,seed),map_location="cuda")
        net=ErrorEstimate().cuda().eval()
        net.load_state_dict(ck["model"])
        subset=source.meta[(~source.meta.condition.isin(ck["held_Re"]))&(source.meta.origin_seed==42)]
        pairs=[(i,j) for i in subset.groupby("file").head(2).index for j in range(1,10)]
        train=evaluate(net,native,source,pairs,mode)
        for label,a in (("unit",1.),("source_scale",ck["alpha"])):
            rows.append(train.assign(role="source_fit",mode=mode,seed=seed,scale=label,alpha=a,
                gain=2*a*train["dot"]-a*a*train.power,orthogonal_gain=2*a*train.ortho_dot-a*a*train.ortho_power,
                reversed_gain=2*a*train.reverse_dot-a*a*train.power))
        rows.append(pd.read_csv(ROOT/"results"/f"full_residual_learned_tangent_{mode}_{seed}_records.csv.gz"))
    d=pd.concat(rows,ignore_index=True)
    p=ROOT/"results"
    d[d.role=="source_fit"].to_csv(p/f"full_residual_learned_fit_records_{seed}.csv.gz",index=False)
    cols=["mse","gain","orthogonal_gain","reversed_gain","parent_dot","parent_power","parent_truth"]
    keys=["role","mode","seed","scale"]
    tables=[]
    for lo,hi in ((2,2),(3,3),(5,5),(9,10),(2,10)):
        g=d[d.window.between(lo,hi)]
        re=g.groupby(keys+["condition","file"])[cols].mean().groupby(keys+["condition"]).mean()
        macro=re.groupby(keys).mean().assign(condition="equal_Re").set_index("condition",append=True)
        tables.append(pd.concat((re,macro)).reset_index().assign(first_window=lo,last_window=hi))
    s=pd.concat(tables,ignore_index=True)
    for k in ("gain","orthogonal_gain","reversed_gain"):
        s[k+"_pct"]=100*s[k]/s.mse
    s["parent_cosine"]=s.parent_dot/np.sqrt(s.parent_power*s.parent_truth).clip(lower=1e-18)
    s.to_csv(p/f"full_residual_learned_shared_summary_{seed}.csv",index=False)
    (p/f"full_residual_learned_audit_{seed}.json").write_text(json.dumps(audit(seed,native,source),indent=2)+"\n")
    print(s.query('condition=="equal_Re" and first_window==2 and last_window==10 and scale=="unit"').pivot_table(
            index="role",columns="mode",values="gain_pct").round(4).to_string())


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,default=42)
    args=parser.parse_args()
    configure("cuda")
    run(args.seed)
