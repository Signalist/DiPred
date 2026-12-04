"""Source-only equal tuning budget. The previously frozen test policies are unaffected."""
import pandas as pd
import torch
from .common import OUT,CFG,AGE,collect,configure
from .source import scores

def main():
    s=scores(collect("dipred","val"),AGE+["prefix_all","joint_recent","span4","span13"],CFG["joint_ridge"])
    fixed=s[s.ridge==1].copy()
    fixed["ridge"]=float("inf");fixed["mse"]=fixed.fixed
    d=pd.concat([s,fixed],ignore_index=True)
    d.to_csv(OUT/"source-sensitivity.csv.gz",index=False)
    m=d.groupby(["phase","arm","ridge"]).mse.mean()
    table=m.loc["age_common"].groupby("arm").idxmin()
    print("separate source best (common issue windows)")
    for arm,idx in table.items():print(arm,idx[1],float(m.loc["age_common"].loc[idx])*1e6)

if __name__=="__main__":
    configure()
    with torch.inference_mode():main()
