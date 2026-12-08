"""Compact primary comparisons retaining both channels, mean/dynamic split and transfer."""
import pandas as pd
from .record import OUT,read


def main():
    lock=read(OUT/"lock.json");agg=pd.read_csv(OUT/"aggregate.csv").set_index(["role","task","method"])
    blocks=pd.read_csv(OUT/"blocks.csv").set_index(["role","task","method"])
    paired=pd.read_csv(OUT/"paired.csv").set_index(["role","task","metric","method","reference"])
    rows=[]
    for role in ("calibration","test","cylinder"):
        for task,pick in lock["selected"].items():
            name=pick.replace(":","-");ref=lock["config"]["foundation"][task]
            one,base=agg.loc[(role,task,name)],agg.loc[(role,task,ref)]
            d,b=blocks.loc[(role,task,name)],blocks.loc[(role,task,ref)]
            row=dict(role=role,task=task,method=name,reference=ref)
            for metric in ("mse","dynamic","mean","temporal_1_3","temporal_4_10","dynamic_amplitude","dynamic_phase","spatial_high","upstream","downstream"):
                row[metric]=one[metric];row["reference_"+metric]=base[metric]
            for metric in ("mse","dynamic"):
                val=paired.loc[(role,task,metric,name,ref)]
                for k in ("n","gain","lo","hi","wins"):row[f"{metric}_{k}"]=val[k]
            for c,label in [(0,"u"),(1,"v")]:
                row[f"{label}_dynamic_gain"]=100*(1-d.loc[d.channel==c,"dynamic"].mean()/b.loc[b.channel==c,"dynamic"].mean())
            final=d[d.block==d.block.max()].mean();control=b[b.block==b.block.max()].mean()
            row["last_pred_truth_power_percent"]=100*final.pred_fluctuation/final.truth_fluctuation
            row["reference_last_power_percent"]=100*control.pred_fluctuation/control.truth_fluctuation
            rows.append(row)
    pd.DataFrame(rows).to_csv(OUT/"primary.csv",index=False)


if __name__=="__main__":main()
