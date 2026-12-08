"""Compare odd response on the registered stable and transition pairs."""

from context_data import ROOT, SEEDS

import numpy as np
import pandas as pd

from fit_phase import save, trusted
from kinematics_data import digest
from score_phase import pairs

OUT = ROOT/"activity_interaction"
KEY = ["domain","rate","file","member"]
METRICS = ("mse","dynamic","mean_field","lag4")
REFS = ("odd_displaced","even_aligned","prior_aligned","odd_response_removed","frozen_point")


def run():
    out = OUT
    out.mkdir(exist_ok=True)
    parent = ROOT/"parity_replicates"
    path = "replicated_windows.csv.gz"
    trusted(parent,path)
    data = pd.read_csv(parent/path)
    target = data[(data.panel=="activity") & data.checkpoint.isin([0,480])]
    assert set(target.stratum)=={"stable","transition"}
    assert target.groupby(["seed",*KEY,"arm"]).stratum.nunique().eq(2).all()
    assert target.groupby(["stratum",*KEY,"arm"]).seed.nunique().eq(len(SEEDS)).all()
    files = target.groupby([*KEY,"arm","stratum"])[list(METRICS)].mean()
    files.reset_index().to_csv(out/"pairs_by_member.csv",index=False)
    result,interactive = [],[]
    rng = np.random.default_rng(62712)
    for (domain,rate),x in files.groupby(level=("domain","rate")):
        frame = x.groupby(level=("file","arm","stratum")).mean()
        for ref in REFS:
            for key in METRICS:
                block = frame[key].unstack(("arm","stratum"))
                gain = {}
                for s in ("stable","transition"):
                    a = block[("odd_aligned",s)].rename(key).to_frame()
                    b = block[(ref,s)].rename(key).to_frame()
                    q = pairs(a,b,key,rng)
                    assert q
                    result.append(dict(domain=domain,rate=rate,stratum=s,metric=key,reference=ref,**q))
                    gain[s] = 100*(1-a[key]/b[key])
                diff = (gain["transition"]-gain["stable"]).to_numpy()
                obs = rng.integers(0,len(diff),size=(3500,len(diff)))
                lo,hi = np.quantile(diff[obs].mean(1),[.025,.975])
                interactive.append(dict(domain=domain,rate=rate,metric=key,reference=ref,
                        files=len(diff),difference_pp=diff.mean(),group_lo=lo,group_hi=hi))
    pd.DataFrame(result).to_csv(out/"paired_effects.csv",index=False)
    pd.DataFrame(interactive).to_csv(out/"within_file_difference.csv",index=False)
    save(out,inputs=digest(parent/"receipt.json"),code=digest(ROOT/"within_activity.py"),
         new_confirmation_opened=0,new_native_denoises=0)


if __name__=="__main__":
    run()
