"""Summarize directional responses and nominal-path diagnostics by sample, seed and window."""
import pandas as pd
from .common import OUT


def main():
    rows=[]
    for path in sorted(OUT.glob("response-*.csv")):
        if path.name=="response-summary.csv":continue
        role,rest=path.stem[len("response-"):].split("-",1)
        if role not in ("fit","validation","calibration"):continue
        name,seed=rest.rsplit("-",1)
        method="REF" if name=="REF" else name.split("-")[1]
        rows.append(pd.read_csv(path).assign(role=role,method=method,seed=int(seed)))
    d=pd.concat(rows,ignore_index=True)
    keys=["role","method","seed","direction","eps","block"]
    g=d.groupby(keys)
    summary=g[["physical_gain","latent_gain"]].agg(["median","min","max"])
    summary.columns=["_".join(v) for v in summary.columns];summary["files"]=g.file.nunique()
    summary.reset_index().to_csv(OUT/"directional-gains.csv",index=False)
    keys=["role","method","seed","direction","eps","file","start"]
    idx=d.groupby(keys).physical_gain.idxmax()
    d.loc[idx,keys+["block","physical_gain","latent_gain","dynamic","mse","power_ratio"]].to_csv(OUT/"worst-directional.csv",index=False)
    prefix=["role","method","seed","file","start","block"]
    nom=d.drop_duplicates(prefix)
    cols=["rho","rho_min","rho_max","z","gate","gate_saturated","readout_abs_above_two","input","input_scale","anchor_scale",
          "increment","mse","dynamic","power_ratio","conditional_mse"]
    nom[prefix+cols].to_csv(OUT/"nominal-diagnostics.csv",index=False)
if __name__=="__main__":main()
