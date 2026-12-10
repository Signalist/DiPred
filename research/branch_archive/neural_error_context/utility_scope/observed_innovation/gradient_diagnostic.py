"""Measure the shared-state gradients of real observed and future objectives."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from fit_innovation import AUXILIARY, HERE, restore, take
from history_basis import native_defaults
from innovation_model import ANCHORS
from kinematics_data import device, digest
from local_data import load_pool
from readout_data import FIT, VALID


def windows(frame):
    # Sample one real window for each distinct original file under a fixed content-independent key.
    query = frame.copy()
    cols = ("role", "file", "member", "origin", "rate")
    keys = query[list(cols)].astype(str).agg("/".join, axis=1)
    query["priority"] = keys.map(lambda x: hashlib.sha256(("innovation-grad/" + x).encode()).hexdigest())
    for domain, block in query.groupby("domain"):
        best = block.sort_values("priority").drop_duplicates("file").head(6)
        yield domain, best.index.to_numpy()


def vector(loss, parameters, retained):
    grad = torch.autograd.grad(loss, parameters, retain_graph=retained)
    return torch.cat([g.detach().float().reshape(-1) for g in grad])


def compare(folder, model, mode, pool, table, split):
    result = []
    params = [p for name, p in model.named_parameters() if name.startswith(("measurement.", "feedback.", "transition."))]
    scale = model.scale
    for domain, ix in windows(table):
        x, h, combo, q, y = take(pool, ix)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            future, obs, *_ = model(x, h, combo, q)
        errors = torch.stack([(future[a] - y).square().mean((0, 1, 3, 4)) for a in ANCHORS]).mean(0)
        observation = vector(AUXILIARY * (obs - x[:, :, 1:]).square().mean() / scale**2, params, True)
        terms = (("full", errors.mean()), ("first5", errors[:5].mean()), ("last5", errors[-5:].mean()))
        for lead, loss in terms:
            forecast = vector(loss / scale**2, params, lead != "last5")
            obs_norm = observation.norm()
            q_norm = forecast.norm()
            direction = (forecast @ observation) / (obs_norm * q_norm).clamp_min(1e-20)
            result.append(dict(fit=folder.name, arm=mode, cohort=domain, split=split, leads=lead,
                               original_files=len(ix), weighted_observed_grad=float(obs_norm),
                               future_grad=float(q_norm), cosine=float(direction),
                               observed_to_future_ratio=float(obs_norm / q_norm.clamp_min(1e-20))))
    return result


def main(a):
    device()
    native_defaults()
    out = {}
    diagnostics = []
    for split, roles in (("fit", FIT), ("development", VALID)):
        pool, table, identities = load_pool(roles)
        pool.pop("error")
        out[split] = identities
        for folder in a.roots:
            for m in ("signed", "motion"):
                model, _ = restore(folder, 42, m)
                diagnostics.extend(compare(folder, model, m, pool, table, split))
        del pool
    report = pd.DataFrame(diagnostics)
    assert report.cosine.abs().max() <= 1.00001
    report.to_csv(a.output, index=False)
    a.output.with_suffix(".json").write_text(json.dumps(dict(
        code=digest(Path(__file__)), sources=out, rows=len(report), auxiliary_weight=AUXILIARY,
        new_native_calls=0, optimizer_steps=0,
        weights={f"{d.name}_{a}": digest(d / "42" / f"{a}.pt") for d in a.roots for a in ("signed", "motion")},
    ), indent=2) + "\n")
    print("Recorded", len(report), "fixed-weight real-window gradient comparisons.", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("roots", nargs="+", type=Path)
    p.add_argument("--output", type=Path, default=HERE / "gradient_diagnostics.csv")
    main(p.parse_args())
