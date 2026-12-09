"""Replicate the source-only fixed-policy advantage and preserve its file sensitivity."""
import numpy as np
import pandas as pd
from research.residual_autoresearch.analysis import reduce,reference
from .common import OUT,SEEDS,read
from .score import archive
from .source_run import run


def main():
    bias=["--explicit-bias"] if read(OUT/"bias-profile.json")["enabled"] else []
    run("sequence","unobserved","--kinds","FIXED","--seeds",719,1301,"--cut",65,*bias)
    run("score","calibration","unobserved","unobserved","--kinds","FIXED","--seeds",719,1301)
    run("score","calibration","unobserved","unobserved","--kinds","FIXED","--modes","reset","no-state")
    run("stability","--kinds","FIXED","--seeds",337,719,1301)
    # A/C selected the initialized multiplicative gate for all six regional fits.
    for task in ("short","lttta"):
        run("score","calibration",task,"direct","--kinds","RPOOL","RFULL","--seeds",337,719,1301,"--modes","unit-gain")
    rows=[]
    for comp in ("episode_plain","CARRY"):
        for seed in SEEDS:
            path=archive("calibration","unobserved",f"unobserved-FIXED-{seed}-w32")
            ref=reference("calibration","unobserved",comp,SEEDS[seed]) if comp=="episode_plain" else archive("calibration","unobserved",f"unobserved-CARRY-{seed}-w32")
            a,b=reduce(path),reduce(ref)
            with np.load(path) as z:files=np.unique(z["files"])
            for drop in [None]+list(files):
                mask=np.ones(len(files),dtype=bool) if drop is None else files!=drop
                g=100*(1-a[mask].mean(0)/b[mask].mean(0))
                rows.append(dict(seed=seed,reference=comp,omitted=drop or "none",files=int(mask.sum()),mse_gain=g[0],dynamic_gain=g[1]))
    pd.DataFrame(rows).to_csv(OUT/"fixed-file-influence.csv",index=False)
if __name__=="__main__":main()
