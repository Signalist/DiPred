"""Serial source experiments. Every expensive child writes its own append-only receipts."""
import argparse
import os
import shutil
import subprocess
import sys
import pandas as pd
from .common import OUT,MODELS,events,read,append,sha,ROOT

PKG="research.residual_memory_closure."


def run(module,*args):
    cmd=[sys.executable,"-m",PKG+module,*map(str,args)]
    print(" ".join(cmd),flush=True);subprocess.run(cmd,check=True)


def prepare():
    if not (OUT/"capture-profile.json").exists():run("capture")
    profile=read(OUT/"capture-profile.json")
    pilot="unobserved-RESET-337-w32"
    spent=next(r["seconds"] for r in events() if r["id"]==pilot+"@1" and "seconds" in r)
    cut=min(profile["original_seconds"])>.060 or spent/260>1.5
    fixed=os.environ.get("DIPRED_MEMORY_MATCHED_UPDATES")
    if fixed is not None:
        if fixed not in ("65","260"):raise ValueError(fixed)
        cut=fixed=="65"
    use=profile["exact"] and profile["capture_seconds"]<.85*min(profile["original_seconds"])
    if cut:
        dest=OUT/"pilots";backup=dest/(pilot+"-260.pt")
        model=MODELS/(pilot+".pt");curve=OUT/f"curve-{pilot}.csv"
        if not backup.exists():
            shutil.copyfile(model,backup)
            shutil.copyfile(curve,dest/"curve-RESET-337-260.csv")
            shutil.copyfile(dest/"RESET-337-step65.pt",model)
            pd.read_csv(curve).query("step<=65").to_csv(curve,index=False)
            append(dict(id=pilot+"-matched65",parent=pilot+"@1",event="selection",step=65,
                        checkpoint=sha(model),pilot=sha(backup),reason="equal truncated schedule across seeds"))
    clip=["--cut",65] if cut else []
    graph=["--capture"] if use else []
    if not (OUT/"bias-profile.json").exists():run("bias_profile")
    bias=["--explicit-bias"] if read(OUT/"bias-profile.json")["enabled"] else []
    if bias and cut:
        for kind in ("RESET","CARRY"):
            name="unobserved-"+kind+"-337-w32"
            dest=OUT/"pilots"/(kind+"-337-original65.pt")
            if dest.exists():continue
            src=MODELS/(name+".pt");curve=OUT/("curve-"+name+".csv")
            if not src.exists() or not curve.exists():run("sequence","unobserved","--kinds",kind,*clip,*graph)
            shutil.copyfile(src,dest);shutil.copyfile(curve,dest.with_suffix(".csv"))
            src.unlink();curve.unlink()
            append(dict(id=name+"-original65",event="selection",parent=name,artifact=str(dest.relative_to(OUT)),
                        checkpoint=sha(dest),reason="preserve original implementation before identical-seed replication"))
    if bias and cut:
        # A completed fit from the worker already in flight at the implementation transition.
        import torch
        for seed in (719,1301):
            for kind in ("RESET","CARRY"):
                name=f"unobserved-{kind}-{seed}-w32"
                model=MODELS/(name+".pt");curve=OUT/("curve-"+name+".csv")
                if not model.exists() or not curve.exists():continue
                if torch.load(model,map_location="cpu")["config"].get("explicit_bias",False):continue
                dest=OUT/"pilots"/f"{kind}-{seed}-original65.pt"
                shutil.copyfile(model,dest);shutil.copyfile(curve,dest.with_suffix(".csv"))
                model.unlink();curve.unlink()
                score=OUT/"legal"/("calibration_unobserved_"+name+"_normal.npz")
                if score.exists():score.rename(dest.with_suffix(".npz"))
                append(dict(id=name+"-original65",event="selection",parent=name,artifact=str(dest.relative_to(OUT)),
                            checkpoint=sha(dest),reason="same implementation for all shortlisted refits"))
                run("sequence","unobserved","--kinds",kind,"--seeds",seed,*clip,*graph,*bias)
                run("score","calibration","unobserved","unobserved","--kinds",kind,"--seeds",seed)
    return clip,graph,bias


def main(stage):
    clip,graph,bias=prepare()
    if stage=="main":
        run("sequence","unobserved","--kinds","RESET","CARRY","--seeds",337,719,1301,*clip,*graph,*bias)
        run("score","calibration","unobserved","unobserved","--kinds","RESET","CARRY","--seeds",337,719,1301)
        run("regional_train")
        for task in ("short","lttta"):
            run("score","calibration",task,"direct","--kinds","RPOOL","RFULL","RTIED","POOL","FULL","--seeds",337,719,1301)
        run("sequence","lttta","--kinds","RESET","CARRY","NOREVEAL","--steps",160,*bias)
        run("score","calibration","lttta","lttta","--kinds","RESET","CARRY","NOREVEAL")
        run("oracle")
    elif stage=="controls":
        run("sequence","unobserved","--kinds","RESET","CARRY","--seeds",337,719,1301,"--suffix","260",*graph,*bias)
        run("score","calibration","unobserved","unobserved","--kinds","RESET260","CARRY260","--seeds",337,719,1301)
        from research.residual_autoresearch.analysis import reduce,reference
        from .score import archive
        import numpy as np
        def cvalue(k):return reduce(archive("calibration","lttta","lttta-"+k+"-337-w32")).mean(axis=0)
        carry=cvalue("CARRY");reset=cvalue("RESET")
        ref=reduce(reference("calibration","lttta","spectral-plain",42)).mean(axis=0)
        gain=100*(1-carry/ref)
        expand=carry[1]<reset[1] and gain[1]>.05 and gain[0]>=-.2
        from .common import write
        write(OUT/"measured-expansion.json",dict(seed=337,carry=carry.tolist(),reset=reset.tolist(),
              gain_vs_strong=gain.tolist(),expand=bool(expand)))
        if expand:
            run("sequence","lttta","--kinds","RESET","CARRY","--seeds",719,1301,"--steps",160,*bias)
            run("score","calibration","lttta","lttta","--kinds","RESET","CARRY","--seeds",719,1301)
        run("sequence","unobserved","--kinds","OPEN","DAMP","FIXED","TEACHER",*clip,*graph,*bias)
        run("score","calibration","unobserved","unobserved","--kinds","OPEN","DAMP","FIXED","TEACHER")
        run("stability")
        for task in ("unobserved","lttta"):
            modes=["zero","reset","freeze","initial","no-state"]
            if task=="lttta":modes+=["no-reveal"]
            run("score","calibration",task,task,"--kinds","CARRY","--modes",*modes)
        run("audit","source")
        run("analysis","source")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=["main","controls"]);main(p.parse_args().stage)
