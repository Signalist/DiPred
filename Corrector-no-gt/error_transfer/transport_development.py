"""Aggregate frozen-release development results by file and Reynolds condition."""
import pandas as pd
from .data import ROOT
from .single_summary import SPANS


def summarize():
    folder=ROOT/"results/matched"
    files=[]
    for pat in ("probability_transport_dev_*","stacked_transport_dev_*","phase_increment_dev_*","phase_increment_stacked_dev_*",
                "signed_gain_dev_*_s42_zero_ordered_speed_lead_full.csv.gz","single_response_dev_400_s42_zero_strong_full.csv.gz"):
        files.extend(folder.glob(pat))
    items=[]
    for path in sorted(set(files)):
        frame=pd.read_csv(path)
        if frame.duplicated(["file","origin","t"]).any():raise ValueError(path)
        for lo,hi in SPANS:
            if hi>frame.t.max()+20:continue
            sel=frame[(frame.t>=lo-1)&(frame.t<hi)]
            group=sel.groupby(["condition","file","origin"])[["mse","dc","cross_ac","pred_ac"]].mean().groupby(["condition","file"]).mean()
            by_re=group.groupby("condition").mean()
            for cond,row in [("equal_Re",by_re.mean()),*by_re.iterrows()]:
                items.append(dict(input=path.name,lo=lo,hi=hi,condition=cond,**row.to_dict()))
    dest=ROOT/"results/transport_development.csv"
    pd.DataFrame(items).to_csv(dest,index=False)
    print("development files",len(set(files)),flush=True)


if __name__=="__main__":summarize()
