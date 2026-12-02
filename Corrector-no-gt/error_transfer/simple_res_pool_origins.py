"""Re-evaluate complete 200-frame releases at interleaved starts on the same development files."""
import argparse

import pandas as pd
import torch

from flow import Native
from .data import Episodes,ROOT
from .simple_res_correspondence_score import load,LONG_ARMS
from .simple_res_dynamics import issue

TAG="simple_res_pool_origins"
ARMS=("no_corrector","simple","bag","pool_fixed","pool_mean","pool_wave","trend","unsigned_trend","pool_shared","pool_magnitude","pool_fixed_mean")
STARTS=(100,300,500)


@torch.inference_mode()
def assess(native,ds,arm,seed):
    model,sha=load(arm,seed,native)
    rows=[]
    for r in ds.rows:
        for origin in STARTS:
            if origin+220>r["frames"]:
                continue
            seq=ds.load([dict(r,start=origin)],200)
            h=seq[:,:,:20].contiguous()
            mean=[];wave=[]
            for j in range(10):
                h,_=issue(model,native,h,"no_corrector" if model is None else "simple")
                err=(h-seq[:,:,20*(j+1):20*(j+2)]).double()
                m=err.mean(2)
                mean.append(m);wave.append((err-m[:,:,None]).square().mean())
            for a,b in ((0,1),(1,2),(1,10),(8,10)):
                m=torch.stack(mean[a:b]);bg=m.mean(0);c=bg.square().mean()
                ev=(m-bg).square().mean();w=torch.stack(wave[a:b]).mean()
                rows.append(dict(file=r["file"],origin=origin,condition=r["re"],seed=seed,arm=arm,
                           lo=20*a+1,hi=20*b,mse=float(c+ev+w),constant=float(c),evolving=float(ev),
                           within=float(w),weight_sha256=sha))
    d=pd.DataFrame(rows)
    assert d.file.nunique()==12 and (d.groupby("file").origin.nunique()==len(STARTS)).all()
    d.to_csv(ROOT/"results"/f"{TAG}_{arm}_{seed}.csv.gz",index=False)
    print("extra starts",arm,seed,len(d)//4,flush=True)


def summarize(seeds,extended=False):
    arms=("no_corrector",*LONG_ARMS) if extended else ARMS
    records=[]
    for seed in seeds:
        data={arm:pd.read_csv(ROOT/"results"/f"{TAG}_{arm}_{0 if arm=='no_corrector' else seed}.csv.gz") for arm in arms}
        keys=["file","origin","condition","lo","hi"]
        metrics=["mse","constant","evolving","within"]
        for arm,d in data.items():
            refs=["long_simple" if extended else "simple"]
            if arm=="pool_fixed":refs+=["pool_fixed_mean","pool_shared","pool_magnitude"]
            if arm=="long_pool_fixed":refs+=["long_pool_fixed_mean","long_pool_shared","long_pool_magnitude"]
            if arm in ("bag","trend"):refs.append("pool_mean")
            if arm=="trend":refs.extend(["bag","unsigned_trend"])
            for ref in refs:
                paired=d.merge(data[ref][keys+metrics],on=keys,suffixes=("","_ref"),validate="one_to_one")
                assert len(paired)==len(d)==len(data[ref])
                for (lo,hi),subset in paired.groupby(["lo","hi"]):
                    vals=metrics+[k+"_ref" for k in metrics]
                    files=subset.groupby(["condition","file"])[vals].mean()
                    grouped=files.groupby("condition").mean()
                    for re,v in [("equal_Re",grouped.mean()),*grouped.iterrows()]:
                        f=files if re=="equal_Re" else files.xs(re)
                        row=dict(arm=arm,seed=seed,control=ref,lo=lo,hi=hi,condition=re,mse=v.mse,
                                 ref_mse=v.mse_ref,better=int((f.mse<f.mse_ref).sum()),files=len(f))
                        row.update({k+"_pp":100*(v[k+"_ref"]-v[k])/v.mse_ref for k in metrics})
                        records.append(row)
    res=pd.DataFrame(records)
    res.to_csv(ROOT/"results"/(TAG+("_long_summary.csv" if extended else "_summary.csv")),index=False)
    print(res.query('condition=="equal_Re" and control in ["simple","long_simple"] and lo==21 and hi==200')[["arm","seed","mse_pp","constant_pp","evolving_pp","within_pp","better"]].to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=("score","summary"))
    p.add_argument("--extended",action="store_true")
    p.add_argument("--arms",nargs="+",choices=(*ARMS,*LONG_ARMS))
    p.add_argument("--seeds",nargs="+",type=int,default=[42,7])
    args=p.parse_args()
    if args.task=="score":
        native=Native();dev=Episodes("dipred","dev")
        for arm in (args.arms or (("no_corrector",*LONG_ARMS) if args.extended else ARMS)):
            for seed in ([0] if arm=="no_corrector" else args.seeds):
                assess(native,dev,arm,seed)
    else:
        summarize(args.seeds,args.extended)
