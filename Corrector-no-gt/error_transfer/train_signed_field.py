"""Fit exact-capacity heads on matched own histories and select within the source partition."""
import argparse
import copy
import hashlib
import inspect
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from flow import CHECKPOINT, Native, sha
from .data import Episodes, ROOT
from .full_residual_train import atomic_save, random_batch, validation
from .signed_field_recurrence import ARMS, SignedField, UNIT

TAG = "signed_field"
R = ROOT / "results"
STEPS = 360
BATCH = 4
INTERVAL = 120
HELD = (10142., 16534., 21647.)


def partitions(source):
    fit, held = copy.copy(source), copy.copy(source)
    fit.rows = [r for r in source.rows if r["re"] not in HELD]
    held.rows = [r for r in source.rows if r["re"] in HELD]
    assert len(fit.rows) + len(held.rows) == len(source.rows) and len(held.rows) == 15
    return fit, held


def plan(source, seed):
    rng = np.random.default_rng(seed)
    out = []
    for step in range(1, STEPS+1):
        depth = 1 if step <= 60 else 2 if step <= 240 else 3
        burn = 0 if depth == 1 else int(rng.integers(0, 11-depth))
        out.append((random_batch(source, rng, BATCH), burn, depth))
    return out


def paths(arm, seed):
    stem = f"{TAG}_{arm}_{seed}"
    return ROOT/"weights"/(stem+".pt"), ROOT/"weights"/(stem+"_resume.pt"), R/(stem+"_curve.csv")


def train(native, fit, held, schedule, arm, seed, factory=SignedField, artifact_paths=paths, criterion=None):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = factory(arm).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.0018, weight_decay=.0001)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=.00012)
    identity = [([(r["file"],r["start"]) for r in rows], burn, depth) for rows,burn,depth in schedule]
    config = dict(arm=arm, seed=seed, steps=STEPS, batch=BATCH, held=list(HELD),
                  fit_files=[r["file"] for r in fit.rows], scale=UNIT, parameters=sum(p.numel() for p in model.parameters()),
                  backbone=sha(CHECKPOINT), code=sha(Path(__file__)),
                  model_code=sha(Path(inspect.getfile(factory))),
                  schedule=hashlib.sha256(json.dumps(identity).encode()).hexdigest())
    if criterion is not None:
        config["criterion_code"] = sha(Path(inspect.getfile(type(criterion))))
    final, resume, output = artifact_paths(arm, seed)
    offset, calls, elapsed, curve = 0, 0, 0., []
    if resume.exists():
        saved = torch.load(resume, map_location="cpu")
        # These versions differ only in optional trainer arguments. The original
        # chart was refactored to expose its unchanged recurrence as a method.
        old_trainer = "a12b710db4097f5d2956eb6caf4d486b33b369aaabff00304b6f489916205da4"
        first_trainer = "6ee3bf095aaf07d7739ee5c6fe924ba1d3b69a01435704a862cd394b0ee6c8c9"
        previous_trainer = "205afc19845c0321bb112e65d14cc22129593bcd1126200b2d655b13c5a78173"
        if saved["config"]["code"]==previous_trainer:
            config["code"] = previous_trainer
        if criterion is None and (saved["config"]["code"]==old_trainer or
                                  factory is SignedField and saved["config"]["code"]==first_trainer):
            config["code"] = saved["config"]["code"]
        old_chart = "e08b5d965ba8d6d4f48f474fcd9c771cb9f4393d04f4fb61f447faafb2f6590d"
        if factory.__module__.endswith(".patch_coefficient_state") and saved["config"]["model_code"]==old_chart:
            config["model_code"] = old_chart
        assert saved["config"] == config
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        lr.load_state_dict(saved["scheduler"])
        torch.set_rng_state(saved["rng"])
        torch.cuda.set_rng_state_all(saved["cuda_rng"])
        offset, calls, elapsed, curve = (saved[k] for k in ("step","calls","seconds","curve"))
        if offset == STEPS:
            assert final.exists() and output.exists()
            return
    selection = held.cases(200, "dev")
    assert not set(r["file"] for r in selection).intersection(config["fit_files"])
    stats = []
    tick = perf_counter()
    for step,(rows,burn,depth) in enumerate(schedule[offset:],offset+1):
        truth = fit.load(rows,20*(burn+depth))
        history = truth[:,:,:20].contiguous()
        context = model.prepare(history)
        with torch.no_grad():
            for j in range(burn):
                raw, residual, _ = model.issue(native, context, history, 20*j)
                history = (raw+residual).contiguous()
        opt.zero_grad(set_to_none=True)
        loss = 0.
        for j in range(burn,burn+depth):
            raw, residual, _ = model.issue(native, context, history, 20*j)
            history = (raw+residual).contiguous()
            error = (history-truth[:,:,20*j+20:20*j+40])/UNIT
            term = error.square().mean() if criterion is None else criterion(error)
            loss = loss + term/depth
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
        opt.step()
        lr.step()
        calls += 4*len(rows)*(burn+depth)
        stats.append((float(loss.detach()), float(gradient)))
        if step % INTERVAL == 0:
            elapsed += perf_counter()-tick
            metrics = validation(model.eval(), native, held, selection)
            model.train()
            if not curve or metrics["primary"] < min(row["primary"] for row in curve):
                atomic_save(dict(model=model.state_dict(),config=config,step=step,metrics=metrics),final)
            average = np.mean(stats,axis=0)
            curve.append(dict(step=step,calls=calls,seconds=elapsed,loss=average[0],gradient=average[1],**metrics))
            atomic_save(dict(model=model.state_dict(),config=config,step=step,calls=calls,seconds=elapsed,
                             optimizer=opt.state_dict(),scheduler=lr.state_dict(),curve=curve,
                             rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()),resume)
            pd.DataFrame(curve).to_csv(output,index=False)
            print(arm,seed,step,calls,metrics,flush=True)
            stats.clear()
            tick = perf_counter()


def load(arm, seed, factory=SignedField, artifact_paths=paths):
    final, resume, _ = artifact_paths(arm,seed)
    selected = torch.load(final,map_location="cpu")
    state = torch.load(resume,map_location="cpu")
    assert state["step"] == STEPS and selected["config"] == state["config"]
    assert selected["step"] == min(state["curve"],key=lambda x:x["primary"])["step"]
    model = factory(arm).cuda().eval()
    model.load_state_dict(selected["model"])
    return model, dict(**selected["config"], selected=selected["step"], calls=state["calls"],
                       seconds=state["seconds"], weight=sha(final))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    args = parser.parse_args()
    native = Native()
    source, held = partitions(Episodes("dipred","fit"))
    schedule = plan(source,args.seed)
    for arm in args.arms:
        train(native, source, held, schedule, arm, args.seed)
