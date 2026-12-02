"""Separate same-history signed error reduction and closed-loop conditional-mean changes."""
import pandas as pd
from .data import ROOT
from .transport_confirmation import SEAL, label
from .single_summary import SPANS
import json


def summarize():
    cfg=json.loads(SEAL.read_text())
    out=[]
    for e in cfg["evaluations"]:
        tag=label(e)
        baseline=pd.read_csv(ROOT/"results/matched"/f"{tag}_calibrated.csv.gz")
        for arm in e["arms"]:
            if arm in ("strong","calibrated"):continue
            own=pd.read_csv(ROOT/"results/matched"/f"{tag}_{arm}.csv.gz")
            keys=["file","origin","condition","t"]
            m=own.merge(baseline[keys+["mse","dc"]],on=keys,suffixes=("","_reference"),validate="one_to_one")
            m["same_history"]=2*m.signed_work-m.increment_energy
            m["closed_loop"]=m.mse_reference-m.mse
            m["through_history"]=m.closed_loop-m.same_history
            m["mean_change"]=m.dc_reference-m.dc
            m["wave_change"]=m.closed_loop-m.mean_change
            for lo,hi in SPANS:
                if hi>e["h"]:continue
                s=m[(m.t>=lo-1)&(m.t<hi)].groupby(["condition","file","origin"])[
                  ["same_history","through_history","closed_loop","mean_change","wave_change","signed_work","increment_energy"]].mean()
                f=s.groupby(["condition","file"]).mean()
                g=f.groupby("condition").mean()
                for condition,values in [("equal_Re",g.mean()),*g.iterrows()]:
                    out.append(dict(cohort=tag,arm=arm,condition=condition,lo=lo,hi=hi,**values.to_dict()))
    pd.DataFrame(out).to_csv(ROOT/"results/transport_feedback_effects.csv.gz",index=False)


if __name__=="__main__":summarize()
