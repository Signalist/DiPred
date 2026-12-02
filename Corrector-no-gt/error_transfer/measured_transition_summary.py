"""Compare measured-trend filters with the paired present-segment estimator."""
import pandas as pd

from .data import ROOT


def summarize():
    result=[]
    for seed in (42,7):
        for tag in ("source","characteristic"):
            path=ROOT/"results"/f"measured_transition_{tag}_s{seed}.csv.gz"
            d=pd.read_csv(path)
            field="direction" if tag=="characteristic" else "revision"
            key=[field,"condition","file","origin","t"]
            current=d[d["mode"]=="current"][key+["direct"]].rename(columns={"direct":"current"})
            within=d[d["mode"]=="reset_window"][key+["direct"]].rename(columns={"direct":"within"})
            x=d.merge(current,on=key,validate="many_to_one").merge(within,on=key,validate="many_to_one")
            assert len(x)==len(d) and not d.duplicated(key+["mode"]).any()
            x["versus_current"]=x.direct-x.current
            x["versus_within"]=x.direct-x.within
            cols=["mse","direct","versus_current","versus_within","energy","accuracy"]
            if tag=="source":
                cols.extend(("brier","pair_log_gain"))
            f=x.groupby(["mode",field,"condition","file"])[cols].mean().groupby(["mode",field,"condition"]).mean()
            for (mode,level),by_re in f.groupby(level=["mode",field]):
                by_re=by_re.droplevel(["mode",field])
                for re,v in [("equal_Re",by_re.mean()),*by_re.iterrows()]:
                    result.append(dict(seed=seed,probe=tag,condition=re,mode=mode,
                                       direction=level if tag=="characteristic" else 0,
                                       revision=level if tag=="source" else False,
                                       direct_pct=100*v.direct/v.mse,vs_current_pct=100*v.versus_current/v.mse,
                                       vs_within_pct=100*v.versus_within/v.mse,**v.to_dict()))
    scores=pd.DataFrame(result)
    scores.to_csv(ROOT/"results/measured_transition_summary.csv",index=False)
    print(scores[(scores.condition=="equal_Re")&(scores["mode"]=="full")][
        ["seed","probe","revision","direction","direct_pct","vs_current_pct","vs_within_pct"]
    ].to_string(index=False))


if __name__=="__main__":
    summarize()
