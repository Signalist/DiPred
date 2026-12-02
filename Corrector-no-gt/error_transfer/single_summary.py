"""File- and condition-paired effects of the single-trajectory increment after frame twenty."""
import itertools
import json

import numpy as np
import pandas as pd

from .data import ROOT

SPANS=((1,20),(21,40),(41,80),(81,160),(21,200),(1,200),(161,200),(1,400),(361,400),
       (1,800),(761,800),(1,840),(801,840),(1,960),(921,960))


def aggregate(plan):
    from .single_confirmation import label
    tag=label(plan)
    frame_dir=ROOT/"results/matched"
    rows=[]
    for arm in plan["arms"]:
        f=pd.read_csv(frame_dir/f"{tag}_{arm}.csv.gz")
        assert f.arm.nunique()==1 and f.arm.iloc[0]==arm
        for lo,hi in SPANS:
            if hi>plan["h"] or (hi in (840,960) and hi!=plan["h"]):continue
            cut=f[(f.t>=lo-1)&(f.t<hi)]
            cols=["mse","dc","cross_ac","pred_ac","plane_radius","plane_angle","outside_plane","jump_mse","high_k_mse"]
            out=(cut.groupby(["condition","file","origin"])[cols].mean().groupby(["condition","file"]).mean())
            out=out.reset_index().assign(arm=arm,lo=lo,hi=hi)
            rows.append(out)
    f=pd.concat(rows,ignore_index=True)
    summary=[]
    for (lo,hi),sub in f.groupby(["lo","hi"]):
        groups=sub.groupby(["arm","condition"]).mean(numeric_only=True).reset_index()
        primary=groups[groups.arm=="corrected"].set_index("condition").sort_index()
        fp=sub.pivot(index=["condition","file"],columns="arm",values="mse")
        if fp.isna().any().any():
            raise ValueError((tag,"incomplete physical pairs"))
        n=len(primary)
        picks=(np.array(list(itertools.product(range(n),repeat=n))) if n<=6 else
               np.random.default_rng(722109).integers(n,size=(20000,n)))
        for arm in plan["arms"]:
            if arm=="corrected":continue
            comp=groups[groups.arm==arm].set_index("condition").sort_index()
            assert comp.index.equals(primary.index)
            a=primary.mse.to_numpy();b=comp.mse.to_numpy()
            gain=100*(1-a[picks].mean(1)/b[picks].mean(1))
            delta=(comp.select_dtypes("number")-primary.select_dtypes("number")).mean()
            summary.append(dict(cohort=tag,lo=lo,hi=hi,comparator=arm,mse=a.mean(),baseline=b.mean(),
                                reduction_pct=100*(1-a.mean()/b.mean()),lo95=np.quantile(gain,.025),hi95=np.quantile(gain,.975),
                                condition_wins=int((a<b).sum()),conditions=n,
                                file_wins=int((fp.corrected<fp[arm]).sum()),files=len(fp),reduction_mse=delta.mse,
                                window_mean=delta.dc,within_block_fluctuation=delta.mse-delta.dc,
                                change_prediction_energy=delta.pred_ac,change_cross_term=-2*delta.cross_ac,
                                radius=delta.plane_radius,angle=delta.plane_angle,complement=delta.outside_plane))
    return pd.DataFrame(summary)


def speed_effects(plan,cuts):
    from .single_confirmation import label
    tag=label(plan)
    folder=ROOT/"results/matched"
    frames=[]
    for arm in ["corrected","strong","unordered"]:
        df=pd.read_csv(folder/f"{tag}_{arm}.csv.gz")
        df["speed_group"]=np.searchsorted(cuts,df.prefix_speed)
        frames.append(df)
    df=pd.concat(frames,ignore_index=True)
    rows=[]
    for lo,hi in [(21,80),(21,200),(161,200),(1,plan["h"])]:
        v=df[(df.t>=lo-1)&(df.t<hi)]
        by_file=v.groupby(["arm","speed_group","condition","file","origin"]).mse.mean().groupby(
            level=["arm","speed_group","condition","file"]).mean().unstack("arm")
        for group_id,sub in by_file.groupby(level="speed_group"):
            cf=sub.groupby(level="condition").mean()
            for arm in ["strong","unordered"]:
                rows.append(dict(cohort=tag,lo=lo,hi=hi,speed_group=int(group_id),comparator=arm,
                                 mse=cf.corrected.mean(),baseline=cf[arm].mean(),
                                 reduction_pct=100*(1-cf.corrected.mean()/cf[arm].mean()),
                                 condition_wins=int((cf.corrected<cf[arm]).sum()),conditions=len(cf),
                                 file_wins=int((sub.corrected<sub[arm]).sum()),files=len(sub)))
    return pd.DataFrame(rows)


if __name__=="__main__":
    cfg=json.loads((ROOT/"results/freeze_single_diffusion.json").read_text())
    df=pd.concat([aggregate(p) for p in cfg["panels"]],ignore_index=True)
    df.to_csv(ROOT/"results/single_diffusion_effects.csv",index=False)
    pd.concat([speed_effects(p,cfg["source_speed_terciles"]) for p in cfg["panels"]],ignore_index=True).to_csv(
        ROOT/"results/single_diffusion_speed_groups.csv",index=False)
    print(df[(df.lo==1)&(df.hi==200)&df.comparator.isin(["native","strong","unordered","previous_plus"])]
          [["cohort","comparator","mse","reduction_pct","condition_wins","conditions"]].to_string(index=False))
