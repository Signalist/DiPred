"""Freeze candidates and pre-registered scoring code before confirmation labels."""
from functools import lru_cache
import subprocess
import numpy as np
from .analysis import reference,reduce
from .record import ROOT,HERE,OUT,MODELS,SEEDS,sha,read,write

FAMILIES={"short":["W-MIX:1400","W-WARP:1400","F-FIR:1400","F-POLE:1400","S-NR:1000","S-D:1000"],
          "unobserved":["M-ANCH:850","M-CURRENT:850","J-F:180","J-F:520","J-R:520","J-G:520"],
          "lttta":["W-MIX:1400","W-WARP:1400","F-FIR:1400","F-POLE:1400","V-NULL:1400","V-DEF:1400","V-OVER:1400","V-FULL:1400"]}
SCRIPTS=["state.py","window.py","poles.py","memory.py","staggered.py","deploy.py","evaluate.py","oracle.py","evaluation.json","analysis.py","audit.py","lock.py"]


def freeze():
    path=OUT/"lock.json"
    if path.exists():raise FileExistsError(path)
    cfg=read(HERE/"evaluation.json");candidates={};allowed={};pick={};frontier={}
    files=[HERE/p for p in SCRIPTS]+[OUT/"audit-source.json",OUT/"sources.json",ROOT/"research/observable_dynamics/score.py"]
    for task,families in FAMILIES.items():
        reference_paths=[reference("calibration",task,cfg["foundation"][task],s) for s in SEEDS.values()]
        files.extend(reference_paths)
        baseline=np.mean([reduce(p) for p in reference_paths],axis=(0,1))
        vals={};allow=[]
        for family in families:
            k,steps=family.split(":")
            paths=[OUT/"legal"/f"calibration_{task}_{k}_{s}_{steps}.npz" for s in SEEDS]
            if not all(p.exists() for p in paths):raise FileNotFoundError([str(p) for p in paths if not p.exists()])
            v=np.mean([reduce(p) for p in paths],axis=(0,1))
            vals[family]=dict(mse=v[0],dynamic=v[1],gain=(100*(1-v/baseline)).tolist(),
                              eligible=bool(v[0]<=baseline[0]*(1+cfg["mse_noninferiority_percentage"][task]/100)))
            for seed in SEEDS:
                key=f"{k}-{seed}-{steps}"
                allow.append(key);files.append(MODELS/f"{key}.pt")
            files+=paths
        if not vals:raise ValueError(task)
        eligible=[k for k,v in vals.items() if v["eligible"]]
        pick[task]=min(eligible,key=lambda k:vals[k]["dynamic"]) if eligible else min(vals,key=lambda k:vals[k]["mse"])
        frontier[task]=[k for k,v in vals.items() if not any(w["mse"]<=v["mse"] and w["dynamic"]<=v["dynamic"] and w!=v for w in vals.values())]
        candidates[task]=vals
        # Mechanistic pilot comparisons are reported at their original matched budget.
        if task=="unobserved":
            for arm in ("J-T","J-F","J-R","J-G","J-C","J-Z"):
                key=f"{arm}-271-180";
                if key not in allow:allow.append(key)
                files.append(MODELS/f"{key}.pt")
        allowed[task]=allow
    for k in ("S-LT","S-LR","S-NT","S-NR","S-D"):
        for s in SEEDS:files.append(MODELS/f"{k}-{s}-1000.pt")
    write(path,dict(code_commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),selected=pick,allowed=allowed,pareto=frontier,source_values=candidates,config=cfg,
                    files={str(p.relative_to(ROOT)):sha(p) for p in sorted(set(files))}))


@lru_cache(maxsize=1)
def verify():
    lock=read(OUT/"lock.json")
    for p,h in lock["files"].items():
        if sha(ROOT/p)!=h:raise ValueError(p)
    return lock


if __name__=="__main__":freeze()
