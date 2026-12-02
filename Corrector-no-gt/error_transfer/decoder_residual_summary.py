"""Pair autonomous decoder readouts by origin, file, and Reynolds number."""
import argparse

import numpy as np
import pandas as pd

from .decoder_residual_closed import R,stem
from .prefix_state_summary import baseline


def summarize(stage,extra):
    rows=[];paired=[];directions=[]
    for seed in (42,7):
        refs={arm:baseline(arm,seed,extra) for arm in ("simple","no_corrector","pool_fixed")}
        choices=[("final","normal"),("clean","normal"),("latent","normal")]
        if stage=="closed" and not extra:
            choices.extend(("latent",mode) for mode in ("early","late","mean"))
        for arm,action in choices:
            label=arm if action=="normal" else f"{arm}@{action}"
            name=stem(arm,seed,16,stage,action,extra)
            refs[label]=pd.read_csv(R/f"{name}_parts.csv.gz")
            df=pd.read_csv(R/f"{name}_directions.csv.gz").query("20<=t<200")
            by=df.groupby(["condition","file"]).mean(numeric_only=True).groupby(level=0).mean()
            for cond,v in [("equal_Re",by.mean()),*by.iterrows()]:
                directions.append(dict(arm=label,seed=seed,condition=cond,
                    change_r2_pct=100*(1-v.change_mse/v.target_energy),
                    boundary_r2_pct=100*(1-v.boundary_mse/v.boundary_energy),
                    large_sign_agreement=v.large_same_sign/v.large_total))
        comparisons=[("latent",k) for k in refs if k!="latent"]+[("clean","final"),("final","simple")]
        for a,b in comparisons:
            keys=["condition","file","origin","lo","hi"]
            j=refs[a].merge(refs[b][keys+["mse","within"]],on=keys,suffixes=("","_ref"),validate="one_to_one")
            for (lo,hi),z in j.groupby(["lo","hi"]):
                assert len(z)==(36 if extra else 24)
                per=z.groupby(["condition","file"])[["mse","mse_ref","within","within_ref"]].mean()
                if (lo,hi)==(21,200):paired.append(per.assign(arm=a,control=b,seed=seed).reset_index())
                by=per.groupby(level=0).mean()
                for cond,v in [("equal_Re",by.mean()),*by.iterrows()]:
                    d=per if cond=="equal_Re" else per.xs(cond)
                    rows.append(dict(seed=seed,arm=a,control=b,condition=cond,lo=lo,hi=hi,mse=v.mse,ref_mse=v.mse_ref,
                                     gain_pct=100*(1-v.mse/v.mse_ref),wave_pp=100*(v.within_ref-v.within)/v.mse_ref,
                                     better=int((d.mse<d.mse_ref).sum()),files=len(d)))
    out=[]
    for (a,b),p in pd.concat(paired).groupby(["arm","control"]):
        f=p.groupby(["condition","file"])[["mse","mse_ref"]].mean()
        assert len(f)==12 and len(p)==24
        rng=np.random.default_rng(481)
        reps=[]
        for _,z in f.groupby(level=0):
            x=z.to_numpy();reps.append(x[rng.integers(len(x),size=(10000,len(x)))].mean(1))
        x,y=np.mean(reps,axis=0).T
        l,h=np.percentile(100*(1-x/y),[2.5,97.5])
        v=f.groupby(level=0).mean().mean()
        out.append(dict(arm=a,control=b,mse=v.mse,ref_mse=v.mse_ref,gain_pct=100*(1-v.mse/v.mse_ref),
                        lo_pct=l,hi_pct=h,better=int((f.mse<f.mse_ref).sum()),files=len(f)))
    tag=f"decoder_residual_{stage}_{'extra' if extra else 'dev'}"
    for kind,df in (("summary",rows),("paired",out),("changes",directions)):
        pd.DataFrame(df).to_csv(R/f"{tag}_{kind}.csv",index=False)
    print(tag,pd.DataFrame(out).round(3).to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--stage",choices=("common","closed"),default="closed")
    p.add_argument("--extra",action="store_true")
    a=p.parse_args();summarize(a.stage,a.extra)
