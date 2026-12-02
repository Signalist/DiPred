"""File-paired contrasts on three common-history physical windows, with Reynolds groups equally weighted."""
import pandas as pd
from .data import ROOT


def summarize():
    rows=[]
    for kind,primary in (("joint_diffusion_probe","joint"),("joint_window_response","paired")):
        for seed in (872,1907):
            file=ROOT/"results/matched"/f"{kind}_dev_k8_n{seed}.csv.gz"
            data=pd.read_csv(file)
            mat=data.pivot(index=["condition","file","origin","t"],columns="arm",values="mse")
            for t in (None,20,60,160):
                block=mat if t is None else mat.loc[mat.index.get_level_values("t")==t]
                per_file=block.groupby(["condition","file"]).mean()
                group=per_file.groupby("condition").mean()
                for other in group.columns:
                    if other==primary:continue
                    for condition in [None,*group.index]:
                        scores=group.mean() if condition is None else group.loc[condition]
                        values=per_file if condition is None else per_file.xs(condition,level="condition")
                        ref,model=scores[other],scores[primary]
                        rows.append(dict(probe=kind,seed=seed,window_start_after_prefix="all" if t is None else t+1,
                                         condition="equal_Re" if condition is None else condition,reference=other,
                                         primary=primary,pred_mse=model,ref_mse=ref,
                                         relative_mse_reduction_pct=100*(ref-model)/ref,
                                         files=len(values),files_improved=(values[primary]<values[other]).sum()))
    out=pd.DataFrame(rows)
    out.to_csv(ROOT/"results/probability_probe_paired.csv",index=False)
    print(out[(out.window_start_after_prefix=="all")&(out.condition=="equal_Re")].to_string(index=False),flush=True)


if __name__=="__main__":summarize()
