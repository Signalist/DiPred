"""Freeze registered file-weighted calibration choices and their matched comparators."""
import subprocess
from functools import lru_cache
import numpy as np
from research.residual_autoresearch.analysis import reference,reduce
from research.residual_autoresearch.record import OUT as PREVIOUS
from .common import OUT,HERE,ROOT,SRC,SEEDS,MODELS,sha,read,write,ck_name
from .score import archive

REF={"short":"spectral-plain","unobserved":"episode_plain","lttta":"spectral-plain"}
GUARD={"short":.5,"unobserved":2.,"lttta":.2}
MATCH={"FULL":"POOL","POOL":"FULL","RFULL":"RPOOL","RPOOL":"RFULL","RTIED":"RFULL","CARRY":"RESET","RESET":"CARRY","OPEN":"CARRY","CARRY260":"RESET260","RESET260":"CARRY260","RLOW":"RSHRINK","RSHRINK":"RLOW","FIXED":"CARRY"}
def families(task):
    measured=[("direct",k) for k in ("POOL","FULL","RPOOL","RFULL","RTIED","RLOW","RSHRINK")]
    recurrent=[(task,k) for k in ("CARRY","RESET","OPEN")+(("CARRY260","RESET260","FIXED") if task=="unobserved" else ())]
    return measured if task=="short" else (recurrent if task=="unobserved" else measured+recurrent)

def freeze():
    path=OUT/"lock.json"
    if path.exists():raise FileExistsError(path)
    allowed={};selected={};controls={};values={};files=[SRC,PREVIOUS/"lock.json",PREVIOUS/"long-input-hashes.csv",HERE/"program.md",OUT/"audit-source.json",OUT/"integrity-source.json",OUT/"capture-profile.json"]
    files.extend(HERE/p for p in ("model.py","regional.py","deploy.py","score.py","lock.py","common.py","direct_train.py","sequence.py","regional_train.py","source_run.py","capture.py","confirm.py","analysis.py","audit.py","decisions.py","bias_profile.py","shrink_train.py"))
    files.extend([ROOT/"research/observable_dynamics/score.py",ROOT/"research/residual_autoresearch/window.py",ROOT/"reliability/checkpoints/current.pt"])
    files.extend(ROOT/p for p in read(SRC)["dependencies"])
    files.extend(ROOT/p for p in ("reliability/networks.py","reliability/backbone.py","research/structured_residual/core.py"))
    files.extend(OUT/p for p in ("bias-profile.json","measured-expansion.json","inputs-source.csv"))
    for task,ref in REF.items():
        refs=[reference("calibration",task,ref,s) for s in SEEDS.values()];files+=refs;base=np.mean([reduce(p) for p in refs],axis=(0,1))
        vals={}
        for family,k in families(task):
            ps=[archive("calibration",task,ck_name(family,k,s,32)) for s in SEEDS]
            if not all(p.exists() for p in ps):continue
            for candidate,reference_file in zip(ps,refs):
                with np.load(candidate) as a,np.load(reference_file) as b:
                    assert np.array_equal(a["files"],b["files"]) and np.array_equal(a["starts"],b["starts"])
            v=np.mean([reduce(p) for p in ps],axis=(0,1));gain=100*(1-v/base)
            vals[family+"-"+k]=dict(mse=float(v[0]),dynamic=float(v[1]),mse_gain=float(gain[0]),dynamic_gain=float(gain[1]),eligible=bool(gain[0]>=-GUARD[task]))
            files.extend(ps)
        required={"unobserved-CARRY","unobserved-RESET","unobserved-CARRY260","unobserved-RESET260","unobserved-FIXED"} if task=="unobserved" else {"direct-POOL","direct-FULL","direct-RFULL","direct-RPOOL","direct-RTIED","direct-RLOW","direct-RSHRINK"}
        if task=="lttta" and read(OUT/"measured-expansion.json")["expand"]:required.update(["lttta-CARRY","lttta-RESET"])
        if not required.issubset(vals):raise RuntimeError(("incomplete source comparison",task,required-set(vals)))
        eligible=[key for key,v in vals.items() if v["eligible"]]
        if not vals:raise ValueError(task)
        best=min(eligible,key=lambda key:vals[key]["dynamic"]) if eligible else min(vals,key=lambda key:vals[key]["mse"])
        family,k=best.split("-");match=family+"-"+MATCH[k]
        if match not in vals:raise ValueError(("missing matched control",task,match))
        selected[task]=best;controls[task]=match;values[task]=vals;allowed[task]=[]
        for label in (best,match):
            f,k=label.split("-")
            for seed in SEEDS:
                name=ck_name(f,k,seed,32);allowed[task].append(name);files.append(MODELS/(name+".pt"))
    write(path,dict(selected=selected,controls=controls,allowed=allowed,calibration=values,guard_percent=GUARD,source_counts=[41,5,10],
                    historic_panels={"test":12,"cylinder":7},sha=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                    files={str(f.relative_to(ROOT)):sha(f) for f in sorted(set(files))}))

@lru_cache(maxsize=1)
def verify():
    lock=read(OUT/"lock.json")
    for p,h in lock["files"].items():
        if sha(ROOT/p)!=h:raise ValueError(p)
    return lock

if __name__=="__main__":freeze()
