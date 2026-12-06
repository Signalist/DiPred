"""Matched fits and full-window source scoring of legal phase coordinates."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analyze_alignment import paired, render
from episode_data import Support
from fit_material import METRICS, REFERENCES, banks, fixed_scales, set_device
from kinematics_data import digest
from measured_attention import ID, batches, choose
from phase_readout import ARMS, PhaseReadout, delta, features
from physical_metrics import rows
from projected_phase import short_issues
from revision_data import load_roles
from revision_refs import compare_simple

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "screen"
BASE = "simple_refit"
STEPS = (360, 720)
FIGURES = dict(native="Native DiPred", simple_refit="Frozen SimpleRes", ordinary_logit="Ordinary combination",
               phase="Aligned timing", history_query="History query", even_control="Even control",
               position_control="Position control", time_control="Time control")


def fit(path, seed, arm, data, prepared, scale, schedule):
    torch.manual_seed(seed)
    part, odd, even = prepared
    context, query = part[arm]
    model = PhaseReadout().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.0005)
    trace, weights = [], {}
    for step, ix in enumerate(schedule, 1):
        q, state = model(context[ix], query[ix])
        d = delta(odd[ix], even[ix], q, arm)
        reference = data[BASE][ix]
        if step == 1:
            assert torch.equal(reference + d, reference)
        error = (reference + d - data["y"][ix]).square().mean((1, 3, 4))
        risk = error.mean() / scale
        opt.zero_grad(set_to_none=True)
        risk.backward()
        overall = torch.nn.utils.clip_grad_norm_(model.parameters(), 3.)
        gradient = model.context.weight.grad.norm()
        if step == 3:
            assert gradient > 0 and model.temporal.weight.grad.norm() > 0
        opt.step()
        with torch.no_grad():
            record = torch.stack((risk, error.mean(), error[:, 0].mean(), error[:, :5].mean(), error[:, -5:].mean(),
                                  d.square().mean(), state.var(dim=2).mean(), overall, gradient,
                                  model.temporal.weight.grad.norm(), q.square().mean().sqrt())).cpu().tolist()
        assert np.isfinite(record).all()
        trace.append((step, *record))
        if step in STEPS:
            weight = path / f"{arm}_{step}.pt"
            torch.save(model.state_dict(), weight)
            weights[str(step)] = digest(weight)
            print(arm, step, "physical training MSE", record[1], flush=True)
    labels = ("step", "loss", "mse", "first", "early5", "late5", "energy", "state_variance", "gradient",
              "context_gradient", "temporal_gradient", "rms_clock")
    pd.DataFrame(trace, columns=labels).to_csv(path / f"{arm}_training.csv", index=False)
    return dict(weights=weights, parameters=sum(p.numel() for p in model.parameters()),
                zero_initial=True, step3_context_gradient=trace[2][9], step3_temporal_gradient=trace[2][10])


def restore(path, arm, step, weights):
    file = path / f"{arm}_{step}.pt"
    assert digest(file) == weights[arm]["weights"][str(step)]
    model = PhaseReadout().cuda().eval()
    model.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
    return model


@torch.inference_mode()
def evaluate(path, data, index, weights):
    prepared, odd, even = features(data)
    y, center = data["y"], data[BASE]
    meta = index[[*ID, "shift"]].to_dict("records")
    record = []
    for step in STEPS:
        for ref in REFERENCES:
            record.extend(dict(x, checkpoint=step) for x in rows(meta, ref, data[ref], y, center))
        for arm in ARMS:
            model = restore(path, arm, step, weights)
            q, _ = model(*prepared[arm])
            p = center + delta(odd, even, q, arm)
            record.extend(dict(x, checkpoint=step) for x in rows(meta, arm, p, y, center))
    return pd.DataFrame(record)


def report(path, raw):
    assert not raw.duplicated([*ID, "shift", "checkpoint", "arm", "lead"]).any()
    assert raw.groupby([*ID, "shift", "checkpoint", "arm"]).lead.size().eq(20).all()
    raw.to_csv(path / "physical_leads.csv.gz", index=False)
    seq = raw.assign(first=raw.mse.where(raw.lead.eq(1)), early5=raw.mse.where(raw.lead.le(5)),
                     late5=raw.mse.where(raw.lead.ge(16)))
    keys = ["panel", "stratum", "checkpoint", "role", "domain", "file", "rate", "arm"]
    files = seq.groupby(keys)[list(METRICS)].mean().reset_index()
    files.to_csv(path / "physical_files.csv", index=False)
    out = []
    for index, group in files.groupby(keys[:3]):
        for arm in ARMS:
            for ref in (*REFERENCES, *ARMS):
                if arm == ref:
                    continue
                pair = group[group.arm.isin((arm, ref))]
                for metric in METRICS[:8]:
                    stats = paired(pair, metric, "arm", arm, ref)
                    out.append(dict(zip(keys[:3], index), arm=arm, reference=ref, metric=metric, **stats))
    pd.DataFrame(out).to_csv(path / "paired.csv", index=False)
    curves = seq.groupby([*keys, "lead"]).mse.mean().groupby(level=[*keys[:3], "arm", "lead"]).mean().reset_index()
    curves.to_csv(path / "curves.csv", index=False)
    for (panel, stratum), g in curves[curves.checkpoint.eq(STEPS[-1])].groupby(keys[:2]):
        m = g.pivot(index="lead", columns="arm", values="mse")
        assert m.index.tolist() == list(range(1, 21))
        render(m, FIGURES, path / f"{panel}_{stratum}")


def main(seed):
    set_device()
    path = OUTPUT / str(seed)
    path.mkdir(parents=True, exist_ok=True)
    bank, labels, registered = banks()
    train, source = choose(bank, labels, "fit")
    valid, held = choose(bank, labels, "development")
    other, targets, archive = load_roles(("source_selection",), ["x", "y", *REFERENCES])
    compare_simple(other)
    other["support"] = short_issues(other["x"], Support())
    assert set(held.file) == set(targets.file)
    assert not set(source.file).intersection(targets.file)
    targets = targets.assign(panel="staggered", stratum="all")
    prepared = features(train)
    first = {name: value[:3] for name, value in train.items()}
    check, odd, even = features(dict(first, y=first["y"].flip(0) + 1.))
    assert all(torch.equal(a[:3], b) for arm in ARMS for a, b in zip(prepared[0][arm], check[arm]))
    history, _, _ = features(dict(first, native=torch.full_like(first["native"], float("nan"))))
    assert all(torch.equal(a, b) for a, b in zip(check["history_query"], history["history_query"]))
    assert torch.equal(prepared[1][:3], odd) and torch.equal(prepared[2][:3], even)
    scale = fixed_scales(train, source)["source"]
    schedule = batches(source, seed, STEPS[-1])
    assert all(source.file.iloc[ix].is_unique for ix in schedule)
    weights = {arm: fit(path, seed, arm, train, prepared, scale, schedule) for arm in ARMS}
    physical = pd.concat((evaluate(path, valid, held.assign(shift=-1), weights),
                          evaluate(path, other, targets, weights)), ignore_index=True)
    assert len(physical) == (len(held) + len(targets)) * 20 * len(STEPS) * (len(ARMS) + len(REFERENCES))
    report(path, physical)
    stamp = dict(code=digest(Path(__file__)), readout=digest(HERE / "phase_readout.py"),
                 renderer=digest(HERE / "phase_directions.py"), registered=registered, staggered_archive=archive,
                 seed=seed, scale=scale, training_files=source.file.nunique(), training_windows=len(source),
                 held_files=held.file.nunique(), held_windows=len(held), staggered_held_windows=len(targets),
                 updates_per_arm=STEPS[-1], draws_sha256=hashlib.sha256(np.stack(schedule).tobytes()).hexdigest(),
                 samples_per_arm=sum(map(len, schedule)), weights=weights, target_replacement_invariant=True,
                 unused_native_query_invariant=True, scored_leads=len(physical), native_calls=0, confirmation_opened=0)
    (path / "receipt.json").write_text(json.dumps(stamp, indent=2) + "\n")
    print("Verified full physical leads:", len(physical), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    main(parser.parse_args().seed)
