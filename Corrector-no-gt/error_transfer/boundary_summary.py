"""Separate inlet prediction gains from correction transported into the interior."""
import pandas as pd
from .data import ROOT


def summarize():
    src=ROOT/"results/matched"
    base=pd.read_csv(src/"signed_gain_dev_400_s42_zero_ordered_speed_lead_full.csv.gz")
    keys=["file","origin","condition","t"]
    ref=base[base.t<200][keys+["mse"]].rename(columns={"mse":"base_mse"})
    rows=[]
    for path in sorted(src.glob("boundary_messages_dev_200_*_zero.csv.gz")):
        m=pd.read_csv(path).merge(ref,on=keys,validate="one_to_one")
        if len(m)!=len(ref):raise ValueError("unmatched release")
        m["direct"]=2*m.signed_work-m.increment_energy
        if ((m.direct-(m.edge_direct+15*m.interior_direct)/16).abs()>1e-10).any():raise ValueError("edge/interior reduction mismatch")
        for lo,hi in ((21,40),(41,80),(81,160),(161,200),(21,200),(1,200)):
            cols=["mse","base_mse","direct","edge_direct","interior_direct"]
            f=m[(m.t>=lo-1)&(m.t<hi)].groupby(["condition","file","origin"])[cols].mean().groupby(["condition","file"]).mean()
            re=f.groupby("condition").mean()
            for condition,v in [("equal_Re",re.mean()),*re.iterrows()]:
                one=f if condition=="equal_Re" else f.xs(condition,level="condition")
                rows.append(dict(arm=m.arm.iloc[0],seed=m.seed.iloc[0],lo=lo,hi=hi,condition=condition,
                                 gain_pct=100*(1-v.mse/v.base_mse),direct_pct=100*v.direct/v.base_mse,
                                 files=len(one),files_improved=(one.mse<one.base_mse).sum(),**v.to_dict()))
    result=pd.DataFrame(rows)
    result.to_csv(ROOT/"results/boundary_message_development.csv",index=False)
    print(result[(result.condition=="equal_Re")&(result.lo==21)&(result.hi==200)][
        ["arm","seed","gain_pct","direct_pct","edge_direct","interior_direct"]].to_string(index=False),flush=True)


if __name__=="__main__":summarize()
