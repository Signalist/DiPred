"""Paired development evaluation for full autonomous trajectories of the matched heads."""
import argparse

import numpy as np
import pandas as pd
import torch

from flow import Native, sha
from .data import Episodes, ROOT
from .metrics import record
from .simple_res_comparison import ARCHIVE, load_original, read
from .simple_res_dynamics import ARMS, TAG, initial, issue, paths

RESULTS=ROOT/"results"
PERIODS=((1,20),(21,40),(41,80),(21,200),(161,200),(201,400),(1,400))


def score_path(arm,seed):
    return RESULTS/f"{TAG}_{arm}_{seed}_windows.csv.gz"


def model_for(arm,seed):
    if arm=="no_corrector":
        return None,"native"
    if arm=="original_simple":
        choice=read(ARCHIVE/"FROZEN.json")["checkpoints"]["selected"]
        return load_original(choice,"cuda").eval(),choice["sha256"]
    kind=arm.split("@")[0]
    dst=paths(kind,seed)[0]
    ck=torch.load(dst,map_location="cpu")
    net=initial(seed)
    net.load_state_dict(ck["model"])
    return net.eval(),sha(dst)


@torch.inference_mode()
def evaluate(native,dev,arm,seed):
    net,checksum=model_for(arm,seed)
    cases=dev.cases(400,"dev")
    assert len(cases)==24
    base,_,action=arm.partition("@")
    kind="simple" if base=="original_simple" else base
    rows=[]
    trace=[]
    def count(module,args):
        if not trace and torch.count_nonzero(args[0]):
            raise ValueError("nonzero initial diffusion state")
        trace.append(int(args[1].item()))
    hook=native.net.net.register_forward_pre_hook(count)
    try:
        for case in cases:
            seq=dev.load([case],400)
            h,state=seq[:,:,:20].contiguous(),None
            for t in range(0,400,20):
                trace.clear()
                h,state=issue(net,native,h,kind,state,action or None)
                assert trace==[99,66,33,0] and h.isfinite().all()
                record(rows,"dipred",seed,"dev",arm,[case],t,h,seq[:,:,20+t:40+t])
    finally:
        hook.remove()
    pd.DataFrame(rows).assign(weight_sha256=checksum).to_csv(score_path(arm,seed),index=False)

    # Warm the CUDA kernels first. Time independent H200 trajectories, including
    # normalization, sampler and head, with no per-step hooks or scoring.
    x=dev.load(cases[:1],20)[:,:,:20].contiguous()
    elapsed=[]
    memory=[]
    for rep in range(8):
        h,state=x,None
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(10):
            h,state=issue(net,native,h,kind,state,action or None)
        end.record()
        end.synchronize()
        if rep:
            elapsed.append(start.elapsed_time(end))
            memory.append(torch.cuda.max_memory_allocated())
    params=sum(p.numel() for p in net.parameters()) if net is not None else 0
    size=sum(p.numel()*p.element_size() for p in net.parameters()) if net is not None else 0
    cost=dict(arm=arm,seed=seed,windows=len(rows),native_calls=len(rows)*4,head_parameters=params,
              head_parameter_bytes=size,memory_state_bytes=0 if state is None else state.numel()*state.element_size(),
              memory_storage_bytes=0 if state is None else state.storage().size()*state.element_size(),
              h200_ms=np.median(elapsed),total_peak_bytes=max(memory),weight_sha256=checksum)
    pd.DataFrame([cost]).to_csv(RESULTS/f"{TAG}_{arm}_{seed}_cost.csv",index=False)
    print("scored",seed,arm,cost["h200_ms"],flush=True)


def paired(frame,ref):
    keys=["condition","file","origin","t"]
    fields=["mse","dc"]
    tab=frame.merge(ref[keys+fields],on=keys,suffixes=("","_ref"),validate="one_to_one")
    assert len(tab)==len(frame)==len(ref)==480
    return tab


def summarize(seeds,arms):
    summaries=[]
    for seed in seeds:
        df={arm:pd.read_csv(score_path(arm,0 if arm in ("no_corrector","original_simple") else seed)) for arm in arms}
        for arm,data in df.items():
            refs=["simple"]
            if arm.startswith("recurrent") and "instant" in df:
                refs.append("instant")
            if arm in ("simple","difference","recurrent") and "no_corrector" in df:
                refs.append("no_corrector")
            if "original_simple" in df and arm=="simple":
                refs.append("original_simple")
            for ref in refs:
                tab=paired(data,df[ref])
                for lo,hi in PERIODS:
                    part=tab[(tab.t>=lo-1)&(tab.t<hi)]
                    files=part.groupby(["condition","file"])[["mse","dc","mse_ref","dc_ref"]].mean()
                    by_re=files.groupby("condition").mean()
                    for re,x in [("equal_Re",by_re.mean()),*by_re.iterrows()]:
                        f=files if re=="equal_Re" else files.xs(re)
                        mg=x.dc_ref-x.dc
                        gain=x.mse_ref-x.mse
                        summaries.append(dict(seed=seed,arm=arm,control=ref,condition=re,lo=lo,hi=hi,
                                              mse=x.mse,control_mse=x.mse_ref,gain_pct=100*gain/x.mse_ref,
                                              mean_pct=100*mg/x.mse_ref,wave_pct=100*(gain-mg)/x.mse_ref,
                                              better=int((f.mse < f.mse_ref).sum()),files=len(f)))
    s=pd.DataFrame(summaries)
    s.to_csv(RESULTS/(TAG+"_summary.csv"),index=False)
    print(s.query('lo==21 and hi==200 and condition=="equal_Re" and control=="simple"')[
        ["seed","arm","mse","gain_pct","mean_pct","wave_pct","better"]].to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("task",choices=["score","summary"])
    parser.add_argument("--arms",nargs="+",default=["no_corrector","original_simple",*ARMS,"recurrent@instant","recurrent@reset_window"])
    parser.add_argument("--seeds",nargs="+",type=int,default=[42,7])
    args=parser.parse_args()
    if args.task=="score":
        native=Native()
        dev=Episodes("dipred","dev")
        for arm in args.arms:
            for seed in ([0] if arm in ("no_corrector","original_simple") else args.seeds):
                evaluate(native,dev,arm,seed)
    else:
        summarize(args.seeds,args.arms)
