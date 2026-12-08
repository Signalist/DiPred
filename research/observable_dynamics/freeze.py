"""Immutable scientific comparison plan and checkpoint digest gate."""
from functools import lru_cache
import numpy as np
from .common import ROOT,HERE,OUT,PREVIOUS,WEIGHTS,SEEDS,read,write,sha
from .score import BASE
from research.temporal_residual.screen import MODELS

PRIMARY="spectral-shared"
ALL=("transport-mixed","transport-teacher","ordinary-mixed","transport-short",
     "spectral-shared","spectral-teacher","spectral-plain")


def names(role,task):
    arms=["raw","simple",BASE[task],PRIMARY,"spectral-teacher","spectral-plain"]
    arms+=["age-learned","age-cosine","age-teacher"]
    if role=="test": arms+=list(ALL[:4])
    if task=="short": arms+=["diffusion-control","diffusion-tape"]
    return arms


def freeze():
    path=OUT/"freeze.json"
    if path.exists(): raise FileExistsError(path)
    files=[HERE/v for v in ("protocol.json","reservation.json","overlap-audit.json","score.py","operator.py","shared.py","diffusion.py","deploy.py","train.py",
        "materialize.py","common.py","freeze.py","state_confirmation.py","transition.py","clock_model.py")]
    files+=[ROOT/"reliability/checkpoints/current.pt",WEIGHTS/"state-transition.pt"]
    for seed in SEEDS:
        files+=[WEIGHTS/f"{a}-{seed}.pt" for a in (*ALL,"diffusion-control","diffusion-tape","age-learned","age-cosine","age-teacher")]
        files+=[MODELS/f"{a}-{seed}.pt" for a in ("tile16_phase","conditioned","episode-unobserved-plain","episode-lttta-pooled_prior")]
        files+=[ROOT/f"research/simpleres_regression/results/extended-distributed-{seed}.pt"]
    scores={}
    for arm in (PRIMARY,"age-learned"):
        vals=[]
        for task in BASE:
            one=[]
            for seed in SEEDS:
                with np.load(OUT/f"score_calibration_{task}_{arm}_{seed}.npz") as z:
                    f=z["frame"][...,0].astype(np.float64)
                    one.append(np.mean([f[z["files"]==i].mean() for i in np.unique(z["files"])]))
            vals.append(np.mean(one))
        scores[arm]=float(np.exp(np.mean(np.log(vals))))
    pick=min(scores,key=scores.get)
    write(path,dict(primary=PRIMARY,calibration_pick=pick,calibration_geometric_mean_mse=scores,panels={r:{t:names(r,t) for t in BASE} for r in ("test","cylinder","reserve","gap")},
       seeds=list(SEEDS),policy="Primary is the single shared spectral readout. Both architectures and exposure controls are reported irrespective of outcomes. No changes after freeze. File-paired ratios of means; 10000 trajectory bootstrap draws; seeds averaged within files.",
       files={str(p.relative_to(ROOT)):sha(p) for p in files}))


@lru_cache(maxsize=1)
def verify():
    ck=read(OUT/"freeze.json")
    for p,v in ck["files"].items():
        if sha(ROOT/p)!=v: raise ValueError(p)
    return ck


if __name__=="__main__": freeze()
