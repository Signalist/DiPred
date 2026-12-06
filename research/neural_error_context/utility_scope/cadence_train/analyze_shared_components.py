"""Decompose physical shared-time errors without selecting or issuing a forecast."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent

def run(root):
    p=pd.read_csv(root/"shared_snapshots.csv.gz")
    # Identity for two predictions against exactly the same target field.
    p["shared_average_mse"]=p[["shared_rate1_mse","shared_rate2_mse"]].mean(axis=1)
    p["between_rate_energy"]=p.shared_disagreement/4
    p["shared_midpoint_mse"]=p.shared_average_mse-p.between_rate_energy
    cols=["shared_average_mse","between_rate_energy","shared_midpoint_mse"]
    assert p.shared_midpoint_mse.min()>=-1.e-10
    by_file=p.groupby(["domain","file","seed","arm"])[cols].mean()
    by_file.to_csv(root/"shared_error_components_files.csv")
    by_file.groupby(level=["domain","seed","arm"]).mean().to_csv(root/"shared_error_components_domains.csv")
    f=by_file.groupby(level=["domain","file","arm"]).mean()
    if "agreement" not in f.index.get_level_values("arm"):
        return
    rows=[]
    rng=np.random.default_rng(684)
    draw={k:rng.integers(ff.index.get_level_values("file").nunique(),
                         size=(4000,ff.index.get_level_values("file").nunique()))
          for k,ff in f.groupby(level="domain")}
    for col in cols:
        for ref in ("fixed_H","erm"):
            boot=[]
            for geo,data in f[col].groupby(level="domain"):
                w=data.unstack("arm")[["agreement",ref]]
                a,b=w.agreement.to_numpy(),w[ref].to_numpy()
                ix=draw[geo]
                estimate=100*(1-a.mean()/b.mean())
                samples=100*(1-a[ix].mean(1)/b[ix].mean(1))
                lo,hi=np.quantile(samples,[.025,.975])
                boot.append((estimate,samples))
                rows.append(dict(domain=geo,measure=col,reference=ref,files=len(w),improvement=estimate,lower=lo,upper=hi))
            point=np.mean([a for a,_ in boot])
            lo,hi=np.quantile(np.stack([b for _,b in boot]).mean(0),[.025,.975])
            rows.append(dict(domain="macro",measure=col,reference=ref,files=sum(x.shape[1] for x in draw.values()),
                             improvement=point,lower=lo,upper=hi))
    pd.DataFrame(rows).to_csv(root/"shared_error_components_bootstrap.csv",index=False)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=HERE)
    run(parser.parse_args().output)
