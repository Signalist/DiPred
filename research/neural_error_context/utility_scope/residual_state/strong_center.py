"""Attach the previously trained X-only center to the unchanged signed covariates."""
import argparse
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from causal_state import HERE, SIGNED, ARMS, BASE_ARMS
from direction_data import CAD, FIT, VALID, prepare, subsets, tiles, file_hash, device
from state_data import digest
from cadence_data import AMP
from stage_model import StageField

CACHE = Path(os.environ.get("DIPRED_STATE_STRONG_CENTER_CACHE", "/tmp/dipred-state-strong-center-v1"))
ANCHOR = CAD / "history_42_1800.pt"


def frozen_center():
    model = StageField("history").cuda().eval().requires_grad_(False)
    state = torch.load(ANCHOR, map_location="cpu")
    assert (state["arm"], state["seed"], state["budget"]) == ("history", 42, 1800)
    model.load_state_dict(state["weights"])
    return model


def hist_inputs(p, ids):
    names = ("hist", "support", "history_issue", "center", "scale")
    return (*[p[k][ids].cuda().float() for k in names], None)


@torch.inference_mode()
def issue_center(role, model):
    un = prepare(role)
    ix = subsets(un, role)
    frames = []
    receipt = []
    for i in range(0, len(ix), 12):
        ids = ix[i:i + 12]
        with torch.autocast(device_type="cuda", dtype=AMP):
            yhat = model(*hist_inputs(un, ids))
        y = un["y"][ids].cuda()
        f = (yhat - y).square().mean((1, 2, 3, 4)).tolist()
        frames.append(tiles(yhat).cpu())
        receipt.extend(dict(un["meta"][j], physical_mse=m, h_plus_sha=digest(yhat[k]))
                       for k, (j, m) in enumerate(zip(ids, f)))
    d = pd.DataFrame(receipt)
    if role in VALID:
        m = pd.read_csv(CAD / "history_42_1800_windows.csv.gz")
        keys = ["role", "domain", "file", "member", "origin", "rate"]
        agree = d.merge(m, on=keys, validate="one_to_one")
        assert len(agree) == len(d) and np.allclose(agree.physical_mse, agree.mse, atol=2e-8, rtol=3e-5)
    form = dict(center=torch.cat(frames), meta=[un["meta"][j] for j in ix])
    code = file_hash(Path(__file__))
    receipt = dict(role=role, physical_forecasts=len(ix), code=code, anchor=file_hash(ANCHOR),
                   source=file_hash(CAD / f"{role}_identity.json"), issued_extra_native=0)
    path = cache_path(role)
    CACHE.mkdir(exist_ok=True, parents=True)
    torch.save(form, path.with_suffix(".part"))
    path.with_suffix(".part").replace(path)
    receipt["cache_sha"] = file_hash(path)
    out = HERE / "strong_center_data"
    out.mkdir(exist_ok=True)
    (out / f"{role}.json").write_text(json.dumps(receipt, indent=2) + "\n")
    d.to_csv(out / f"{role}_windows.csv.gz", index=False)
    print(role, len(ix), flush=True)


def cache_path(role):
    version = file_hash(ANCHOR)[:12] + file_hash(CAD / f"{role}_identity.json")[:12]
    return CACHE / f"{role}_{version}.pt"


def centered(role):
    from direction_data import load
    p = load(role)
    extra = torch.load(cache_path(role), map_location="cpu")
    assert extra["meta"] == p["meta"]
    h = extra["center"]
    return dict(p, h=h, risk=(p["y"] - h).square().mean(-1))


def program(name, filename):
    spec = importlib.util.spec_from_file_location(name, SIGNED / filename)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    return runner


def fit(out, seeds, steps, arms):
    from causal_state import ResidualState, state_inputs
    p = program("original_fit_with_stronger_state_center", "fit_signed.py")
    p.Innovation = ResidualState
    p.model_inputs = state_inputs
    p.load = centered
    for seed in seeds:
        p.run(out, arms, seed, steps)
        for arm in arms:
            c = out / f"{arm}_{seed}_{steps}_identity.json"
            r = json.loads(c.read_text())
            r.update(center_weights=file_hash(ANCHOR), resolved_model_code=file_hash(HERE / "causal_state.py"),
                     runner_code=file_hash(Path(__file__)))
            c.write_text(json.dumps(r, indent=2) + "\n")


def score(out, seeds, steps, arms):
    from run_state import scoring_program
    s = scoring_program()
    s.load = centered
    s.run(out, seeds, steps, arms)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "fit", "score"))
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    p.add_argument("--steps", type=int, default=1800)
    p.add_argument("--arms", nargs="+", choices=ARMS, default=BASE_ARMS)
    p.add_argument("--out", type=Path, default=HERE / "strong_pilot")
    a = p.parse_args()
    if a.action == "prepare":
        device()
        torch.backends.cudnn.allow_tf32 = True
        model = frozen_center()
        for role in VALID + FIT:
            issue_center(role, model)
    elif a.action == "fit":
        fit(a.out, a.seeds, a.steps, a.arms)
    else:
        score(a.out, a.seeds, a.steps, a.arms)
