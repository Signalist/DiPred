"""Source-only model selection, protocol-matched confirmation and regime transfer."""
import argparse
import hashlib
import json
import time
from dataclasses import asdict

import numpy as np
import torch

from .cl_model import Arm, encode_arm
from .cl_source import CACHE, SEEDS, save_atomic
from .cl_train import RESULTS, cached_batch, name, predict, screen_arms, train
from .common import ROOT, sha
from .cl_evaluate import BASELINES, CODES, diagnostics, evaluate, open_run, slices

LOCK = CACHE / "selection-shared.json"
PROBE = CACHE / "screen-shared-calibration.pt"
SCREEN = "shared-screen"
DIRECTIONS = ("gram","conditional","cross-window","regime","diffusion")


def wait_for(path):
    if not path.exists():
        print("Waiting for", path.name, flush=True)
    while not path.exists():
        time.sleep(15)
    return path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.no_grad()
def calibration_scores(path, data):
    net, config = open_run(path, None, None)
    scores = []
    for begin in range(0,len(data["meta"]),6):
        ids = torch.arange(begin, min(len(data["meta"]),begin+6))
        chunk = cached_batch(data,ids,torch.zeros(len(ids),dtype=torch.long),9,"cuda")
        q, _, stages = predict(net,chunk)
        _,w = diagnostics(slices(q),slices(chunk["target"].unbind(1)),slices(stages))
        scores.extend(zip(w["physical_mse"].mean(1).tolist(),w["mean_mse"].mean(1).tolist(),
                          w["dynamic_mse"].mean(1).tolist(),w["fluctuation_ratio"].mean(1).tolist()))
    by_file = {}
    for m, row in zip(data["meta"],scores):
        by_file.setdefault(m["file"],[]).append(row)
    return dict(metrics=["physical_mse","mean_mse","dynamic_mse","fluctuation_ratio"],
                by_file={k:np.mean(v,axis=0).tolist() for k,v in by_file.items()},
                by_origin=[dict(**m, values=list(row)) for m,row in zip(data["meta"],scores)])


def fixed_controls():
    return [Arm("cross-window",intra=True),Arm("cross-window",inter=True),
            Arm("cross-window",intra=True,inter=True)]


def select():
    if LOCK.exists():
        return json.loads(LOCK.read_text())
    arms = screen_arms()
    metrics = {}
    for seed in SEEDS:
        data = torch.load(wait_for(CACHE/f"shared-calibration-B-{seed}.pt"),map_location="cpu")
        for arm in arms:
            path = wait_for(RESULTS/(name(arm,seed,SCREEN,"fit")+".pt"))
            record=CACHE/"shared-screen-scores"/(path.stem+".pt")
            if not record.exists():
                save_atomic(calibration_scores(path,data),record)
            metrics[path.stem] = torch.load(record,map_location="cpu")
            print("Calibration",path.stem,flush=True)
    torch.save(metrics,PROBE)
    selected = {}
    gains = {}
    for direction in DIRECTIONS:
        candidates = [a for a in arms if a.method==direction and not a.random]
        ranking = []
        for a in candidates:
            no = Arm("no-cl",a.features,0)
            pairs = []
            for seed in SEEDS:
                cl = metrics[name(a,seed,SCREEN,"fit")]["by_file"]
                control = metrics[name(no,seed,SCREEN,"fit")]["by_file"]
                paired = np.array([cl[f][2] for f in cl]).mean(), np.array([control[f][2] for f in cl]).mean()
                pairs.append(100 * (1 - paired[0] / paired[1]))
            ranking.append((float(np.mean(pairs)),a,pairs))
        primary = [r for r in ranking if r[1].features.startswith("XPF")] if direction=="diffusion" else ranking
        top = max(primary,key=lambda row:row[0])
        selected[direction] = asdict(top[1])
        gains[direction] = [dict(arm=asdict(a),gain=g,per_seed=ps) for g,a,ps in ranking]
    outcome = dict(seeds=SEEDS,selector="mean paired dynamic gain on the registered source calibration files",
                   screen_reference="common shared SimpleRes closed-loop histories, no held-out labels in issuance",
                   diffusion_primary="Select among arms that actually consume a frozen diffusion-stage feature. X and XP remain input controls.",
                   selected=selected,calibration_ranking=gains,calibration_sha256=digest(PROBE),
                   input_hashes={str(rel):sha(ROOT/rel) for rel in (
                       "reliability/checkpoints/current.pt",
                       "research/simpleres_regression/results/extended-lock.json",
                       "research/temporal_residual/results/source-calibration.json",
                       "results/residual_dynamics/protocol.json",
                       "metadata/manifest.json")})
    tmp = LOCK.with_suffix(".partial")
    tmp.write_text(json.dumps(outcome,indent=2)+"\n")
    tmp.replace(LOCK)
    return outcome


def confirmations(steps):
    receipt = select()
    winners = [Arm(**x) for x in receipt["selected"].values()]
    controls = [Arm(**{**x,"random":True}) for x in receipt["selected"].values()]
    strong = fixed_controls()
    frozen_arms = list(dict.fromkeys(winners+controls+strong+[Arm("no-cl",a.features,0) for a in winners]))
    closed_checkpoints = []
    for seed in SEEDS:
        fit = torch.load(wait_for(CACHE/f"shared-fit-B-{seed}.pt"),map_location="cpu")
        for a in frozen_arms:
            closed_checkpoints.append(train(a,seed,"closed",steps,fit))
    return closed_checkpoints


def score_for_selection(path):
    data = torch.load(evaluate(path, "calibration", "B"), map_location="cpu")
    values = {}
    for batch in data["results"]:
        region = batch["segments"]["1-180"]
        for i, case in enumerate(batch["meta"]):
            values.setdefault(case["file"], []).append([
                float(region[k][i].mean()) for k in ("dynamic_mse", "fluctuation_ratio")
            ])
    return np.stack([np.mean(v, axis=0) for v in values.values()]).mean(0)


def combination(checkpoints, steps):
    lock = json.loads(LOCK.read_text())
    same_input = []
    for d, config in lock["selected"].items():
        arm = Arm(**config)
        scores = []
        if arm.features != "XP":
            continue
        for seed in SEEDS:
            match = RESULTS / (name(Arm("no-cl", arm.features, 0),seed,"closed","fit")+".pt")
            cl = RESULTS / (name(arm,seed,"closed","fit")+".pt")
            a,b = score_for_selection(match),score_for_selection(cl)
            scores.append([float(100*(1-b[0]/a[0])),float(abs(np.log(b[1]))-abs(np.log(a[1])))])
        same_input.append((d,arm,scores))
    candidates = [item for item in same_input if all(x[0] > 0 and x[1] <= .02 for x in item[2])]
    candidates.sort(key=lambda item: -float(np.mean([x[0] for x in item[2]])))
    arm = None
    if len(candidates) >= 2:
        l,r=[item[1] for item in candidates[:2]]
        arm=Arm("combined","XP",l.weight+r.weight,encode_arm(l)+"+"+encode_arm(r),l.intra or r.intra,l.inter or r.inter)
    evidence = dict(criteria="positive source-calibration dynamic gain per seed with comparable physical fluctuation",
                    candidates=[dict(direction=d,source_scores=s) for d,_,s in same_input],
                    selected=asdict(arm) if arm else None)
    path=CACHE/"combination.json"
    if path.exists():
        assert json.loads(path.read_text())==evidence
    else:
        path.write_text(json.dumps(evidence,indent=2)+"\n")
    print("Combination receipt",evidence,flush=True)
    if arm is not None:
        for seed in SEEDS:
            fit=torch.load(CACHE/f"shared-fit-B-{seed}.pt",map_location="cpu")
            checkpoints.append(train(arm,seed,"closed",steps,fit))
    return checkpoints


def history_scores(checkpoints):
    selection = json.loads(LOCK.read_text())
    selected = [Arm(**v) for v in selection["selected"].values()]
    # Mechanism checks always include the priority conditional and cross-window hypotheses.
    diagnosed = [a for a in selected if a.method in ("conditional","cross-window") or
                 any(r["arm"]==asdict(a) and min(r["per_seed"])>0
                     for r in selection["calibration_ranking"][a.method])]
    all_configs = {path:torch.load(path,map_location="cpu")["config"] for path in checkpoints}
    for seed in SEEDS:
        for baseline in BASELINES:
            for role in ("calibration","test","cylinder"):
                for task in ("B","A","C"):
                    evaluate(None,role,task,seed=seed,baseline=baseline,label_lock=LOCK,
                             leads=360 if task=="B" and baseline!="Strong" else None)
    for path in checkpoints:
        for role in ("calibration","test","cylinder"):
            for task in ("B","A","C"):
                evaluate(path,role,task,label_lock=LOCK,leads=360 if task=="B" else None)
    for path,config in all_configs.items():
        arm = Arm(**config["arm"])
        if arm in diagnosed or (arm.method=="no-cl" and arm.features in {a.features for a in diagnosed}):
            for mode in CODES[1:]:
                evaluate(path,"calibration","B",label_lock=LOCK,diagnostic=mode)


def infinite_horizon(checkpoints, lock):
    # Trained heads are the same byte-identical checkpoints used at 180.
    selected = json.loads(lock.read_text())["selected"]
    valid = [Arm(**a) for a in selected.values()]
    valid.extend(Arm("no-cl",a.features,0) for a in tuple(valid))
    valid.extend(Arm(**{**config,"random":True}) for config in selected.values())
    primary = set(valid+fixed_controls())
    for seed in SEEDS:
        for baseline in ("Backbone","SimpleRes"):
            for role in ("calibration","test","cylinder"):
                evaluate(None,role,"B",seed=seed,baseline=baseline,label_lock=lock,leads=360)
    for cp in checkpoints:
        conf = torch.load(cp,map_location="cpu")["config"]
        arm = Arm(**conf["arm"])
        if arm not in primary:
            continue
        for role in ("calibration","test","cylinder"):
            eval_path=evaluate(cp,role,"B",label_lock=lock,leads=360)
            reference=evaluate(cp,role,"B",label_lock=lock)
            a,b=[torch.load(path,map_location="cpu")["results"] for path in (reference,eval_path)]
            for short,long in zip(a,b):
                assert short["meta"]==long["meta"]
                for j in range(9):
                    assert torch.equal(short["frame"][j]["physical_mse"],long["frame"][j]["physical_mse"])
                if short.get("forecast_prefix_sha256"):
                    assert short["forecast_prefix_sha256"]==long["forecast_prefix_sha256"]
            if arm.method in ("no-cl","cross-window") and arm.features=="XP" and not arm.random:
                evaluate(cp,role,"B",label_lock=lock,leads=360,diagnostic="state-reset")



def regime_holdout(steps, selected=False):
    if selected:
        winner=Arm(**json.loads(wait_for(LOCK).read_text())["selected"]["regime"])
    else:
        winner=Arm("regime")
    for seed in SEEDS:
        data=torch.load(wait_for(CACHE/f"shared-fit-B-{seed}.pt"),map_location="cpu")
        # Both Re groups are chosen by the count of eligible fit trajectories, before scoring.
        groups={}
        for r in data["meta"]:
            reynolds=int(r["file"].split("_",1)[0])
            groups.setdefault(reynolds,set()).add(r["file"])
        held_out=sorted(groups,key=lambda k:(-len(groups[k]),k))[:2]
        for re in held_out:
            for a in (Arm("no-cl","XP",0),winner,Arm(**{**asdict(winner),"random":True})):
                cp=train(a,seed,"closed",steps,data,held_out=re)
                evaluate(cp,"fit","B",label_lock=LOCK)


def diffusion_controls(steps):
    checkpoints=[]
    for seed in SEEDS:
        data=torch.load(wait_for(CACHE/f"shared-fit-B-{seed}.pt"),map_location="cpu")
        for f in ("X","XP","XPFcontrol","XPF"):
            for a in (Arm("no-cl",f,0),Arm("diffusion",f)):
                checkpoints.append(train(a,seed,"closed",steps,data))
    wait_for(LOCK)
    for cp in checkpoints:
        for role in ("calibration","test","cylinder"):
            for task in ("A","B","C"):
                evaluate(cp,role,task,label_lock=LOCK)



def main():
    p=argparse.ArgumentParser()
    p.add_argument("--closed-steps",type=int,default=120)
    p.add_argument("--phase",choices=("select","confirm","regime","evaluate","reproduce","diffusion-control","short-reproduction","regime-selected"),required=True)
    opts=p.parse_args()
    if opts.phase=="select":
        select()
    elif opts.phase=="confirm":
        confirmations(opts.closed_steps)
    elif opts.phase in ("regime","regime-selected"):
        regime_holdout(opts.closed_steps,selected=opts.phase=="regime-selected")
    elif opts.phase=="diffusion-control":
        diffusion_controls(opts.closed_steps)
    elif opts.phase=="short-reproduction":
        wait_for(LOCK)
        for path in sorted(RESULTS.glob("reproduction-*.pt")):
            for role in ("calibration","test"):
                evaluate(path,role,"A",label_lock=LOCK,diagnostic="registered-short")
    elif opts.phase=="reproduce":
        wait_for(LOCK)
        for cp in sorted(RESULTS.glob("reproduction-*.pt")):
            for role in ("calibration","test"):
                for task in ("A","B"):
                    evaluate(cp,role,task,label_lock=LOCK)
    else:
        checkpoints=combination(confirmations(opts.closed_steps),opts.closed_steps)
        history_scores(checkpoints)
        infinite_horizon(checkpoints,LOCK)


if __name__=="__main__":
    main()
