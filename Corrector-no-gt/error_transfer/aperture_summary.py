"""Matched direct and autonomous MSE changes for propagation inside the observable region."""
import pandas as pd
from .data import ROOT


def summarize():
    directory=ROOT/"results/matched"
    baseline=pd.read_csv(directory/"signed_gain_dev_400_s42_zero_ordered_speed_lead_full.csv.gz")
    items=[]
    for pattern in ("aperture_transport_dev*.csv.gz","motion_likelihood_dev*.csv.gz"):
        for path in sorted(directory.glob(pattern)):
            own=pd.read_csv(path)
            keys=["condition","file","origin","t"]
            horizon=own.t.max()+20
            ref=baseline[baseline.t<horizon][keys+["mse"]].rename(columns={"mse":"reference"})
            m=own.merge(ref,on=keys,validate="one_to_one")
            if len(m)!=len(ref) or len(m)!=len(own):raise ValueError((path,"nonmatching releases"))
            m["direct"]=2*m.signed_work-m.increment_energy
            for lo,hi in ((21,40),(41,80),(81,160),(21,200),(1,200),(161,200)):
                z=m[(m.t>=lo-1)&(m.t<hi)].groupby(["condition","file","origin"])[["direct","mse","reference","valid_area"]].mean().groupby(["condition","file"]).mean()
                re=z.groupby("condition").mean()
                for condition,s in [("equal_Re",re.mean()),*re.iterrows()]:
                    f=z if condition=="equal_Re" else z.xs(condition,level="condition")
                    items.append(dict(input=path.name,lo=lo,hi=hi,condition=condition,direct=s.direct,
                                      direct_pct=100*s.direct/s.reference,mse=s.mse,baseline=s.reference,
                                      gain_pct=100*(1-s.mse/s.reference),files_improved=(f.mse<f.reference).sum(),
                                      files_directly_improved=(f.direct>0).sum(),files=len(f),valid_area=s.valid_area))
    pd.DataFrame(items).to_csv(ROOT/"results/aperture_development.csv",index=False)


if __name__=="__main__":summarize()
