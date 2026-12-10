"""Summarize the matched ERM and history seed/budget runs in physical units."""
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
REGIMES=["role","domain","rate"]
METRICS=["mse","first","early5","late5","dynamic","mean_field","lag1","lag4"]
REFERENCES=["history","fixed_H","prior_final","ordinary_ridge","ordinary_logit","strong_direct","native","simple_refit"]

def pairs(f,budget,scope):
    rows=[]
    for seed,by_seed in f.groupby("seed"):
        use=by_seed.set_index("arm")
        assert not use.index.duplicated().any(),(scope,seed)
        for ref in REFERENCES:
            for m in METRICS:
                rows.append(dict(budget=budget,scope=scope,seed=seed,reference=ref,metric=m,files=int(by_seed.file_count.iloc[0]),
                                 absolute_erm=use.loc["erm",m],absolute_reference=use.loc[ref,m],
                                 mse_reduction=100*(1-use.loc["erm",m]/use.loc[ref,m])))
    return rows

def run():
    regimes=[]
    scopes=[]
    for budget in (900,1800):
        r=HERE/f"budget_{budget}"
        tab=pd.read_csv(r/"files.csv.gz")
        per_domain=tab.groupby(REGIMES+["seed","arm"])[METRICS].mean()
        a=per_domain.reset_index()
        counts=tab.groupby(REGIMES).file.nunique().rename("file_count").reset_index()
        a=a.merge(counts,on=REGIMES,validate="many_to_one")
        for k,part in a.groupby(REGIMES):
            scopes.extend(pairs(part,budget,"/".join(map(str,k))))
        for name,frame in (
            ("all_source",per_domain),
            ("paired_numeric",per_domain.loc["sim_validation"]),
            ("unpaired_source",per_domain.loc[["source_selection","valid"]]),
        ):
            h=frame.unstack("arm")
            for ref in REFERENCES:
                for m in METRICS:
                    log_risk=np.log(h[m].erm/h[m][ref])
                    for s,part in log_risk.groupby("seed"):
                        regimes.append(dict(budget=budget,scope=name,seed=s,reference=ref,metric=m,
                                            strata=len(part),mse_reduction=100*(1-np.exp(part.mean()))))
        dev=pd.read_csv(HERE/"development"/f"budget_{budget}"/"files.csv")
        for role,raw in dev.groupby("role"):
            group=raw.groupby(["seed","arm"])[METRICS].mean().reset_index().assign(file_count=raw.file.nunique())
            scopes.extend(pairs(group,budget,role))
    pd.DataFrame(regimes).to_csv(HERE/"budget_macro_seeds.csv",index=False)
    pd.DataFrame(scopes).to_csv(HERE/"budget_scope_seeds.csv",index=False)

if __name__=="__main__":
    run()
