"""Compare matched ways to use the same two global precisions on independent autonomous paths."""
import pandas as pd
import numpy as np

from .data import ROOT
from .error_chain_closed import scored_name
from .prefix_state_summary import baseline

R=ROOT/"results"


def summarize():
    rows=[];boots=[]
    for cohort,extra in (("dev",False),("extra",True)):
        paired=[]
        for seed in (42,7):
            refs={a:baseline(a,seed,extra) for a in ("simple","pool_fixed","no_corrector")}
            for arm in ("constant","constant_local","constant_direct","joint"):
                modes=("normal","local","direct","clear","reverse_change") if arm=="constant" and not extra else ("normal",)
                for action in modes:
                    label=arm if action=="normal" else arm+"@"+action
                    refs[label]=pd.read_csv(R/(scored_name("closed",arm,12,seed,action,extra)+"_parts.csv.gz"))
            keys=["condition","file","origin","lo","hi"]
            for name,f in refs.items():
                if name=="constant":continue
                z=refs["constant"].merge(f[keys+["mse","within"]],on=keys,validate="one_to_one",suffixes=("","_ref"))
                for (lo,hi),sub in z.groupby(["lo","hi"]):
                    assert len(sub)==(36 if extra else 24)
                    g=sub.groupby(["condition","file"])[["mse","mse_ref","within","within_ref"]].mean()
                    if (lo,hi)==(21,200):paired.append(g.assign(control=name,seed=seed).reset_index())
                    by=g.groupby(level=0).mean()
                    for cond,m in [("equal_Re",by.mean()),*by.iterrows()]:
                        files=g if cond=="equal_Re" else g.xs(cond)
                        rows.append(dict(cohort=cohort,seed=seed,control=name,condition=cond,lo=lo,hi=hi,mse=m.mse,
                            ref_mse=m.mse_ref,gain_pct=100*(1-m.mse/m.mse_ref),within_pp=100*(m.within_ref-m.within)/m.mse_ref,
                            better=int((files.mse<files.mse_ref).sum()),files=len(files)))
        for name,f in pd.concat(paired).groupby("control"):
            assert len(f)==24
            g=f.groupby(["condition","file"])[["mse","mse_ref"]].mean()
            rng=np.random.default_rng(1967);reps=[]
            for _,v in g.groupby(level=0):
                x=v.to_numpy();reps.append(x[rng.integers(len(x),size=(10000,len(x)))].mean(1))
            a,b=np.mean(reps,axis=0).T;l,h=np.percentile(100*(1-a/b),[2.5,97.5])
            m=g.groupby(level=0).mean().mean()
            boots.append(dict(cohort=cohort,control=name,gain_pct=100*(1-m.mse/m.mse_ref),lo_pct=l,hi_pct=h,
                              better=int((g.mse<g.mse_ref).sum()),files=len(g)))
    pd.DataFrame(rows).to_csv(R/"error_chain_constant_release_summary.csv",index=False)
    pd.DataFrame(boots).to_csv(R/"error_chain_constant_paired.csv",index=False)


def auxiliary():
    rows=[];paired=[]
    for extra in (False,True):
        cohort="extra" if extra else "dev"
        files=[]
        for seed in (42,7):
            paths=[R/(scored_name("closed",arm,12,seed,"normal",extra)+"_parts.csv.gz")
                   for arm in ("constant_direct","constant_repeat")]
            a,b=map(pd.read_csv,paths)
            keys=["condition","file","origin","lo","hi"]
            z=a.merge(b[keys+["mse","within"]],on=keys,suffixes=("","_ref"),validate="one_to_one")
            for (lo,hi),period in z.groupby(["lo","hi"]):
                assert len(period)==(36 if extra else 24)
                per=period.groupby(["condition","file"])[["mse","mse_ref","within","within_ref"]].mean()
                if (lo,hi)==(21,200):files.append(per.reset_index())
                by=per.groupby(level=0).mean()
                for cond,m in [("equal_Re",by.mean()),*by.iterrows()]:
                    f=per if cond=="equal_Re" else per.xs(cond)
                    rows.append(dict(cohort=cohort,seed=seed,lo=lo,hi=hi,condition=cond,mse=m.mse,ref_mse=m.mse_ref,
                        gain_pct=100*(1-m.mse/m.mse_ref),within_pp=100*(m.within_ref-m.within)/m.mse_ref,
                        better=int((f.mse<f.mse_ref).sum()),files=len(f)))
        g=pd.concat(files).groupby(["condition","file"])[["mse","mse_ref"]].mean()
        rng=np.random.default_rng(1967);rep=[]
        for _,v in g.groupby(level=0):
            x=v.to_numpy();rep.append(x[rng.integers(len(x),size=(10000,len(x)))].mean(1))
        a,b=np.mean(rep,axis=0).T;l,h=np.percentile(100*(1-a/b),[2.5,97.5])
        m=g.groupby(level=0).mean().mean()
        paired.append(dict(cohort=cohort,gain_pct=100*(1-m.mse/m.mse_ref),lo_pct=l,hi_pct=h,
                           better=int((g.mse<g.mse_ref).sum()),files=len(g)))
    pd.DataFrame(rows).to_csv(R/"error_chain_auxiliary_summary.csv",index=False)
    pd.DataFrame(paired).to_csv(R/"error_chain_auxiliary_paired.csv",index=False)


if __name__=="__main__":
    summarize()
    auxiliary()
