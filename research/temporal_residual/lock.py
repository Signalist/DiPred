"""Register all choices and weight identities before opening either confirmation panel."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from .data import HERE,OUT,ROOT,records,read,sha,write
from .evaluation import SHORT,SEEDS
from .extra_long import COMMON,POOLED
from .screen import MODELS

CANDIDATE={
    "short": ("conditioned","tile16_phase","spectral"),
    "unobserved": ("conditioned","tile16_phase","episode_current","episode_anchor","episode_prior",
                   "episode_complete","episode_mean"),
    "lttta": ("conditioned","tile16_phase","episode_current","episode_anchor","episode_prior","episode_complete",
              "episode_mean","episode_pooled_current","episode_pooled_prior","episode_pooled_prior_mean")
}
SHORT_FINAL=tuple(dict.fromkeys(SHORT+("conv40","envelope","orderless","tile16_fixed","tile16_envelope","tile16_phase",
                                      "hind_defect","hind_overlap","hind_both","hind_refit")))
LONG_COMMON=("raw","simple","conv40","spectral","conditioned","tile16_phase","episode_current","episode_anchor",
             "episode_prior","episode_mean","episode_complete")+COMMON
FINAL={"short":SHORT_FINAL,"unobserved":LONG_COMMON,"lttta":LONG_COMMON+POOLED}
DEPENDENCIES=("model.py","reliability/backbone.py","reliability/networks.py","reliability/checkpoints/current.pt",
              "research/structured_residual/core.py","research/corrector_simple_baseline/model.py","research/simpleres_regression/model.py")


def score(task,name):
    prefix="short-calibration-" if task=="short" else f"long-calibration-{task}-"
    results=[]
    for seed in ((42,) if name=="raw" else SEEDS):
        p=OUT/f"{prefix}{name}-{seed}.csv.gz"
        df=pd.read_csv(p,usecols=["file","lead","channel","start","mse"])
        assert df.file.nunique()==10 and len(df)==(120*40 if task=="short" else 20*360)
        assert not df.duplicated(["file","lead","channel","start"]).any()
        results.append(df.groupby("file").mse.mean().mean())
    return float(np.mean(results))


def register():
    path=OUT/"lock.json"
    if path.exists(): raise RuntimeError("Confirmation lock already exists")
    ranking={s:{m:score(s,m) for m in arms+("raw","simple","conv40")+(() if s=="short" else ("episode_plain",))}
             for s,arms in CANDIDATE.items()}
    winner={s:min(row,key=row.get) for s,row in ranking.items()}
    external={s:list(dict.fromkeys(["raw","simple","conv40","conditioned",m]+
                    (["episode_current","episode_plain"] if s=="unobserved" else []))) for s,m in winner.items()}
    files=list(MODELS.glob("*.pt"))+list(HERE.glob("*.py"))+[HERE/"protocol.json",HERE/"cylinder.json"]
    files+=[ROOT/f for f in DEPENDENCIES if (ROOT/f).is_file()]
    files+=list((ROOT/"research/simpleres_regression/results").glob("extended-distributed-*.pt"))
    files+=[OUT/f"source-{s}.json" for s in ("fit","validation","calibration")]
    write(path,dict(criteria="One native issue per block; minimize across-seed, equal-file calibration MSE within each declared candidate family. Two-issue hindcast remains secondary. Equal-file ratio of means and paired trajectory bootstrap for confirmation. Seven-cylinder transfer is separately reported.",
                    candidates=ranking,winner=winner,final=FINAL,external=external,
                    split_sizes={s:len(v) for s,v in records().items()},
                    hashes={str(f.relative_to(ROOT)):sha(f) for f in sorted(files)}))
    print(winner,flush=True)


def verify():
    lock=read(OUT/"lock.json")
    for p,v in lock["hashes"].items():
        if sha(ROOT/p)!=v: raise ValueError("Locked artifact changed: "+p)
    return lock


if __name__=="__main__":
    if sys.argv[1]=="register": register()
    else: verify()
