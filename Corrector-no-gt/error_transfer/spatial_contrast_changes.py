"""Compare errors in predicted window-to-window residual changes on autonomous rollouts."""
import pandas as pd

from .spatial_contrast import R,stem


def summarize():
    rows=[]
    keys=["file","origin","condition","region","t"]
    metrics=["estimate_mse","direct_mse","unchanged_mse","gain_same_input"]
    for extra in (False,True):
        label="extra" if extra else "dev"
        for seed in (42,7):
            def read(arm,mode):
                return pd.read_csv(R/f"{stem(arm,seed,extra,mode)}_changes.csv.gz")
            refs=[("unsigned","normal"),("local","normal")]
            if not extra:refs.extend([("signed","identity"),("signed","reset")])
            candidate=read("signed","normal")
            for arm,mode in refs:
                ref=read(arm,mode)
                joint=candidate.merge(ref[keys+metrics],on=keys,suffixes=("","_ref"),validate="one_to_one")
                assert len(joint)==len(candidate)==len(ref)
                for lo,hi in ((21,40),(41,80),(21,200),(161,200)):
                    eligible=joint[(joint.t>=lo-1)&(joint.t<hi)]
                    for region,chunk in eligible.groupby("region"):
                        means=chunk.groupby(["condition","file"])[metrics+[k+"_ref" for k in metrics]].mean()
                        levels=means.groupby(level=0).mean()
                        for cond,v in [("equal_Re",levels.mean()),*levels.iterrows()]:
                            rows.append(dict(cohort=label,seed=seed,condition=cond,region=region,lo=lo,hi=hi,arm=arm,mode=mode,
                                change_mse=v.estimate_mse,ref_change_mse=v.estimate_mse_ref,
                                gain_pct=100*(1-v.estimate_mse/v.estimate_mse_ref),
                                target_energy_diff_pct=100*(1-v.unchanged_mse/v.unchanged_mse_ref)))
    pd.DataFrame(rows).to_csv(R/"spatial_contrast_paired_changes.csv",index=False)


if __name__=="__main__":
    summarize()
