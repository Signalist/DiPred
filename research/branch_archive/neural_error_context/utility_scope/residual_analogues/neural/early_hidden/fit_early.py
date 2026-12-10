"""Evaluate whether first-call hidden contrasts improve the measured twenty-frame forecast."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analyze_alignment import paired, render
from band_basis import norm, tile
from bind_stage_archive import OUT as BINDING
from capture_early import HERE, load
from early_model import ARMS, correction, cue_directions, inputs, midpoint
from fit_material import METRICS, set_device
from kinematics_data import digest
from measured_attention import batches
from physical_metrics import rows
from stage_directions import BASE, group, project, q_basis
from stage_state import StageState, _reshape

STEPS = (240, 480)
OUT = HERE / "results"
REFS = ("native", "simple_refit", "ordinary_logit", "prior_final", "linear", "strong_state_history",
        "empirical", "fforma6", "persistence", "past_mean")
LABELS = {"native": "Native", "simple_refit": "SimpleRes", "midpoint": "Fixed midpoint",
          "early_clean": "First clean output", "early_hidden": "First hidden contrast",
          "hidden_shift": "Shifted first hidden", "hidden_final": "Final hidden contrast",
          "final_only": "Final physical", "parallel_hidden": "Parallel first hidden"}
RAW_METRICS = ("mse", "first", "early5", "late5", "dynamic", "mean_field", "lag1", "lag4")


def restore(root, arm, step, identity):
    path = root / f"{arm}_{step}.pt"
    assert digest(path) == identity["weights"][arm]["checkpoints"][str(step)]
    head = StageState().cuda().eval()
    head.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return head


def fit(root, data, sequence, arm, scale, seed):
    torch.manual_seed(seed)
    model = StageState().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.0005)
    events, stamps = [], {}
    for k, ids in enumerate(sequence, 1):
        bank = {name: val[ids] for name, val in data.items() if name != "y"}
        center = midpoint(bank)
        delta, state = correction(model, bank, arm)
        issue = center + delta
        if k == 1:
            assert torch.equal(issue, center)
        e = issue - data["y"][ids]
        per = e.square().mean((1, 3, 4))
        loss = per.mean() / scale
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 3.)
        real_grad = model.local.weight.grad.norm()
        state_grad = model.state.weight_hh_l0.grad.norm()
        if k == 4:
            assert real_grad > 0 and state_grad > 0
        opt.step()
        with torch.no_grad():
            vals = torch.stack((loss, per.mean(), per[:, 0].mean(), per[:, :5].mean(), per[:, -5:].mean(),
                                (e-e.mean(2, keepdim=True)).square().mean(), delta.square().mean(),
                                state.var(dim=2).mean(), grad, real_grad, state_grad)).cpu().tolist()
        assert np.isfinite(vals).all()
        events.append((k, *vals))
        if k in STEPS:
            name = root / f"{arm}_{k}.pt"
            torch.save(model.state_dict(), name)
            stamps[str(k)] = digest(name)
            print(arm, k, "minibatch physical MSE", f"{vals[1]:.8g}", flush=True)
    names = ("update", "loss", "mse", "first", "early5", "late5", "dynamic", "correction_energy",
             "state_variance", "grad", "input_grad", "state_grad")
    pd.DataFrame(events, columns=names).to_csv(root / f"{arm}_training.csv", index=False)
    return {"checkpoints": stamps, "parameters": sum(p.numel() for p in model.parameters()),
            "zero_init": True, "gradient_update4": dict(zip(names[-2:], events[3][-2:]))}


@torch.inference_mode()
def prediction(model, bank, arm):
    deltas = []
    for ids in np.array_split(np.arange(len(bank["x"])), max(1, (len(bank["x"]) + 11) // 12)):
        obs = {k: v[ids] for k, v in bank.items() if k != "y"}
        delta, _ = correction(model, obs, arm)
        assert delta.isfinite().all()
        deltas.append(delta)
    return midpoint(bank) + torch.cat(deltas)


def oracle(bank, center, arm):
    # Give each candidate one scalar per identical block after excluding known directions.
    b, x = bank["native"], bank["x"]
    _, probe = cue_directions(bank, arm)
    _, four = cue_directions(bank, "early_clean")
    clean = bank["clean99"] - b
    span = [bank["ordinary_logit"] - bank[BASE], b - center, clean, four]
    basis = q_basis([group(tile(v)) for v in span])
    v = project(group(tile(probe)), basis)
    denom = norm(v)
    u = torch.where(denom > 1e-9, v / denom.clamp_min(1e-12), 0.)
    true = group(tile(bank["y"] - center)).double()
    d = (true * u).sum(-1, keepdim=True) * u
    return center + _reshape(d.float(), x)


def report(root, data, index, stamp):
    record = index.to_dict("records")
    center = midpoint(data)
    all_scores = []
    for step in STEPS:
        out = {**{k: data[k] for k in REFS}, "midpoint": center}
        out.update({arm: prediction(restore(root, arm, step, stamp), data, arm) for arm in ARMS})
        if step == STEPS[-1]:
            for arm in ("early_hidden", "hidden_shift", "hidden_final"):
                out[f"oracle_{arm}"] = oracle(data, center, arm)
        for arm, yhat in out.items():
            z = rows(record, arm, yhat, data["y"], data[BASE])
            all_scores.extend(dict(r, checkpoint=step) for r in z)
    raw = pd.DataFrame(all_scores)
    raw.to_csv(root / "physical_leads.csv.gz", index=False)
    leads = ["role", "domain", "file", "origin", "rate", "arm", "checkpoint"]
    assert not raw.duplicated([*leads, "lead"]).any()
    assert raw.groupby(leads).lead.nunique().eq(20).all()

    binder = pd.read_csv(BINDING / "matched_windows.csv")
    bound = binder[binder.role.eq("source_selection") & binder.binding.eq("verified_context_target_and_native")]
    chosen = raw.merge(bound[["file", "origin"]], on=["file", "origin"], how="inner", validate="many_to_one")
    assert chosen[["file", "origin"]].drop_duplicates().shape[0] == 15
    groups = ["checkpoint", "role", "domain", "file", "rate", "arm"]
    summary = []
    by_file = []
    curves = []
    for name, part in (("canonical", raw), ("bound_start", chosen)):
        t = part.assign(first=part.mse.where(part.lead.eq(1)), early5=part.mse.where(part.lead.le(5)),
                        late5=part.mse.where(part.lead.ge(16)))
        f = t.groupby(groups)[list(METRICS)].mean().reset_index()
        by_file.append(f.assign(panel=name))
        for step, f_step in f.groupby("checkpoint"):
            means = f_step.groupby("arm").mse.mean().to_dict()
            for arm in ("early_hidden", "early_clean", "oracle_early_hidden", "oracle_hidden_shift", "oracle_hidden_final"):
                for ref in sorted(set(f_step.arm) - {arm}):
                    if arm not in means:
                        continue
                    for metric in RAW_METRICS:
                        stats = paired(f_step[f_step.arm.isin((arm, ref))], metric, "arm", arm, ref)
                        summary.append(dict(panel=name, checkpoint=step, arm=arm, reference=ref, metric=metric,
                                            arm_mse=means[arm], reference_mse=means[ref], **stats))
        curve = t.groupby([*groups, "lead"]).mse.mean().groupby(level=["checkpoint", "arm", "lead"]).mean()
        curves.append(curve.reset_index().assign(panel=name))
        m = curve.loc[STEPS[-1]].unstack("arm")
        assert list(m.index) == list(range(1, 21))
        render(m, LABELS, root / name)
    pd.concat(by_file, ignore_index=True).to_csv(root / "physical_files.csv", index=False)
    pd.DataFrame(summary).to_csv(root / "paired.csv", index=False)
    pd.concat(curves, ignore_index=True).to_csv(root / "curves.csv", index=False)
    return len(raw)


def main(seed):
    set_device()
    root = OUT / str(seed)
    root.mkdir(exist_ok=True, parents=True)
    (data, train, fit_identity), (held, valid, eval_identity) = load()
    schedule = batches(train.assign(panel="canonical"), seed, STEPS[-1])
    scale = float((data["y"] - midpoint(data)).square().mean())
    mini = {k: v[:2] for k, v in data.items()}
    for arm in ARMS:
        one = inputs(mini, arm)
        two = inputs(dict(mini, y=mini["y"].roll(1, dims=0)+42.), arm)
        assert all(torch.equal(a, b) for a, b in zip(one, two))
    stamp = dict(code=digest(Path(__file__)), model=digest(HERE / "early_model.py"),
                 archive=digest(HERE / "archive" / "receipt.json"), seed=seed, data={"fit": fit_identity, "held": eval_identity},
                 train_count=len(train), train_files=train.file.nunique(), held_count=len(valid), held_files=valid.file.nunique(),
                 training_scale=scale, schedule=hashlib.sha256(np.stack(schedule).tobytes()).hexdigest(),
                 updates_per_arm=STEPS[-1], batch_size=len(schedule[0]), new_denoises_in_optimizer=0,
                 independent_confirmation_opened=0)
    stamp["weights"] = {arm: fit(root, data, schedule, arm, scale, seed) for arm in ARMS}
    assert len({m["parameters"] for m in stamp["weights"].values()}) == 1
    stamp["physical_leads"] = report(root, held, valid, stamp)
    (root / "receipt.json").write_text(json.dumps(stamp, indent=2) + "\n")
    print("Saved", stamp["physical_leads"], "original lead scores", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    main(parser.parse_args().seed)
