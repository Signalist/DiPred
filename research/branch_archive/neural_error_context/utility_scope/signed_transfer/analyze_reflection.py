"""Match the reflected readouts with their preregistered unreflected controls."""
from pathlib import Path

import pandas as pd

from analyze_alignment import HERE,paired,neural

METRICS=("mse","common","first","early5","late5","dynamic","mean_field","lag1","lag4")

def main():
    out=HERE/"reflection"
    neural(out)
    base=pd.read_csv(HERE/"neural_free/files.csv.gz").query("seed==42")
    other=pd.read_csv(out/"files.csv.gz")
    base=base[base.arm.isin(["free","history_free","old_full","old_history","fixed_H"])]
    base=base.assign(arm=base.arm.replace({"free":"unreflected","history_free":"unreflected_history"}))
    both=pd.concat([base,other[other.arm.isin(["free","history_free"])]],ignore_index=True)
    stats=[]
    groups=[("all_source",both)]+[(k,p) for k,p in both.groupby("role")]
    for scope,part in groups:
        for reference in ["unreflected","unreflected_history","history_free","old_full","old_history","fixed_H"]:
            for m in METRICS:
                if m=="common" and scope!="sim_validation":
                    continue
                t=paired(part,m,"arm","free",reference)
                stats.append(dict(scope=scope,arm="free",reference=reference,metric=m,**t))
    pd.DataFrame(stats).to_csv(out/"matched_reflection.csv",index=False)

if __name__=="__main__":
    main()
