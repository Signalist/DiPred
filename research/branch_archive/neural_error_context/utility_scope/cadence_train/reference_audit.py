"""Quantify paired complementarity of the fixed contenders with explicit oracle labels."""
import pandas as pd
import torch

from cadence_data import HERE,REFS,prepare

@torch.inference_mode()
def run():
    d=prepare("sim_validation")
    m=pd.DataFrame(d["meta"])
    predictors=["fixed_H","native","strong_direct","prior_final","ordinary_ridge","ordinary_logit","fforma6","empirical"]
    for q in predictors:
        p=d["refs"][:,REFS.index(q)]
        m[q]=(p-d["y"]).square().mean((1,2,3,4)).numpy()
    m["prior_final_help"]=m.prior_final<m.fixed_H
    m["native_help"]=m.native<m.fixed_H
    m["oracle_history_or_prior"]=m[["fixed_H","prior_final"]].min(axis=1)
    m["oracle_history_or_ridge"]=m[["fixed_H","ordinary_ridge"]].min(axis=1)
    count=m.groupby(["domain","file","boundary"]).prior_final_help.nunique()
    m["within_endpoint_switch"]=[count.loc[row.domain,row.file,row.boundary]==2 for row in m.itertuples()]
    meta=m[["role","domain","file","rate","origin","boundary","raw_boundary","dt","time_observed","prior_final_help",
         "native_help","within_endpoint_switch"]]
    keys=["domain","rate"]
    tabs=[]
    for label,mask in [("all",m.rate.notna()),("switched",m.within_endpoint_switch),
                        ("prior_useful",m.prior_final_help),("prior_harmful",~m.prior_final_help)]:
        stat=m[mask].groupby(keys+["file"])[predictors+["oracle_history_or_prior","oracle_history_or_ridge"]].mean()
        base=stat.groupby(level=keys).mean()
        q=base.reset_index().melt(id_vars=keys,var_name="arm",value_name="mse")
        q["scope"]=label
        tabs.append(q)
    meta.join(m[predictors+["oracle_history_or_prior","oracle_history_or_ridge"]]).to_csv(HERE/"prefit_complement.csv",index=False)
    pd.concat(tabs,ignore_index=True).to_csv(HERE/"prefit_domains.csv",index=False)
    status=count.reset_index().groupby("domain").prior_final_help.agg(["count",lambda a:int((a==2).sum())])
    status.columns=["total_pairs","switch_pairs"]
    status.to_csv(HERE/"prefit_switch_counts.csv")
    print(status.to_string(),flush=True)

if __name__=="__main__":
    run()
