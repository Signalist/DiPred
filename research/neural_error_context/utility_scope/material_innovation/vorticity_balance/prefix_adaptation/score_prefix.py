"""Score a frozen seed with paired physical and directional diagnostics."""

import argparse
import hashlib
from pathlib import Path

import pandas as pd
import torch

from analyze_alignment import render
from issue_prefix_adapt import restore
from kinematics_data import digest
from motion_controls import SEEDS
from run_innovations import KEYS, read_json, write
from sampling_context.score_context import METRICS, boot, gain
from score_innovations import shared_clock
from sequence_model import UNIT, low, synthesize
from prefix_model import ARMS
from train_prefix import ANCHORS, COMPRESS, HERE, OUT, Panel, configure, prefix_evidence

LABELS = dict(native="Native", simple_refit="SimpleRes", strong_native="Strong Native-aware",
              strict_history="Strict history", inverse_auxiliary="Inverse short-error blend",
              fit_blend="Frozen blend", free_convex="Learned convex", frozen="Frozen orthogonal",
              no_step="No update", one_step="One step", ridge="Ridge", mispaired="Mismatched")
REPORT = ("native", "simple_refit", "strong_native", "strict_history", "inverse_auxiliary",
          "fit_blend", "free_convex", "frozen", *ARMS)
TRACK = ("native", "simple_refit", "strong_native", "frozen", *ARMS)


def paired(full):
    records = []
    for panel, p in full.groupby("panel"):
        for scope, t in (("whole", p), ("common_clock", shared_clock(p))):
            for rate, d in [("all", t), *((str(k), v) for k, v in t.groupby("rate"))]:
                metrics = METRICS if scope == "whole" else ("mse",)
                for seed, z in [(0, d), *((k, v) for k, v in d.groupby("seed"))]:
                    f = z.groupby(["group", "file", "arm"])[list(metrics)].mean()
                    for metric in metrics:
                        w = f[metric].unstack("arm")
                        for method in ARMS:
                            for ref in ("native", "simple_refit", "strong_native", "strict_history",
                                        "inverse_auxiliary", "fit_blend", "free_convex", "frozen", "no_step",
                                        "ridge", "mispaired"):
                                if ref == method:
                                    continue
                                pairs = w[[method, ref]].dropna()
                                result = boot(pairs, gain)
                                if result:
                                    records.append(dict(panel=panel, scope=scope, rate=rate, seed=int(seed), metric=metric,
                                                        arm=method, reference=ref, improved_files=int(
                                                            pairs[method].lt(pairs[ref]).sum()), **result))
    return pd.DataFrame(records)


def external_references(seed, panel):
    root = ANCHORS / str(seed)
    freeze = read_json(root / "receipt.json")
    path = root / "references.csv.gz"
    assert digest(path) == freeze["references"]
    table = pd.read_csv(path)
    table = table[table.panel.eq(panel) & table.arm.isin(REPORT)]
    control = root / "convex"
    receipt = control / "receipt.json"
    assert digest(receipt) == freeze["arms"]["convex"]
    path = control / "physical_leads.csv.gz"
    assert digest(path) == read_json(receipt)["products"][path.name]
    learn = pd.read_csv(path)
    learn = learn[learn.panel.eq(panel) & learn.checkpoint.eq(600)].assign(arm="free_convex")
    return pd.concat([table, learn], ignore_index=True)


@torch.no_grad()
def directional(p, pred):
    base = p.reference
    err = p.truth - base
    axis = (1, 3, 4)
    r = []
    for name, update in (
        ("learned_increment", pred["one_step"] - base),
        ("retrained_adaptation_difference", pred["one_step"] - pred["no_step"]),
        ("same_weights_adaptation_difference", pred["one_step"] - pred["removed"]),
        *((f"{mode}_lag{lag}", synthesize(p.features[mode][:, 4+j*2:6+j*2].sinh()*UNIT))
          for mode in ("one_step", "ridge", "mispaired") for j, lag in enumerate((1, 4))),
    ):
        energy = update.square().mean(axis)
        parallel = (update * err).mean(axis)
        norm = (energy * err.square().mean(axis)).clamp_min(1e-24).sqrt()
        coeff = parallel / energy.clamp_min(1e-12)
        cos = parallel / norm
        low_err = low(err)
        low_u = low(update)
        p1 = (low_u * low_err).mean(axis)
        r1 = ((low_u.square().mean(axis) * low_err.square().mean(axis)).clamp_min(1e-24)).sqrt()
        ratio = torch.stack((energy, parallel, cos, 2 * parallel - energy, coeff, p1 / r1), 2).cpu().numpy()
        for j in range(20):
            r.append(p.idx[list(KEYS)].assign(direction=name, lead=j+1, energy=ratio[:, j, 0],
                     dot=ratio[:, j, 1], cosine=ratio[:, j, 2], utility=ratio[:, j, 3],
                     oracle_scale=ratio[:, j, 4], low_band_cosine=ratio[:, j, 5]))
    return pd.concat(r, ignore_index=True)


def tensor_hash(k, v):
    info = (k, tuple(v.shape), str(v.dtype))
    h = hashlib.sha256(repr(info).encode())
    h.update(memoryview(v.detach().cpu().contiguous().numpy()).cast("B"))
    return h.hexdigest()


@torch.no_grad()
def predict(seed, panel):
    prefix, heads = restore(seed)
    p = Panel(panel, seed)
    p.prepare(prefix, seed)
    predictions = dict(frozen=p.reference)
    predictions.update({arm: p.issue(heads[arm], arm) for arm in ARMS})
    predictions["removed"] = p.issue(heads["one_step"], "no_step")
    frozen_digest = {k: tensor_hash(k, z) for k, z in predictions.items()}
    # Loading future data is the last operation after prediction and fingerprinting.
    p.target()
    checks = {}
    for k in ARMS:
        direction = p.direction.double()
        d = (predictions[k] - p.reference).double()
        norms = (direction.square().sum((1,3,4)) * d.square().sum((1,3,4))).clamp_min(1e-24).sqrt()
        checks[k] = ((direction*d).sum((1,3,4)).abs() / norms).max().item()
        assert checks[k] < 0.001
    evidence = [r for k, z in predictions.items() for r in p.score(k, z, 600)]
    table = pd.concat([pd.DataFrame(evidence), external_references(seed, panel)], ignore_index=True)
    assert table.groupby([*KEYS, "arm"]).lead.nunique().eq(20).all()
    assert table.groupby("arm").size().eq(len(p.idx)*20).all()
    direction = directional(p, predictions)
    short = prefix_evidence(prefix, *p.prefix(), 600)
    return (table.assign(seed=seed), direction.assign(seed=seed), short.assign(seed=seed),
            dict(issued=frozen_digest, maximum_parallel_cosine=checks))


def main(seeds):
    configure()
    dest = HERE / "results"
    dest.mkdir(exist_ok=True)
    raw, d, short, proofs = [], [], [], {}
    for seed in seeds:
        for panel in ("source_held", "registered_replay"):
            f, q, v, proof = predict(seed, panel)
            raw.append(f)
            d.append(q)
            short.append(v)
            proofs[f"{seed}/{panel}"] = proof
    full = pd.concat(raw, ignore_index=True)
    full.to_csv(dest/"physical_leads.csv.gz", index=False, compression=COMPRESS)
    pd.concat(d, ignore_index=True).to_csv(dest/"directional.csv.gz", index=False, compression=COMPRESS)
    pd.concat(short, ignore_index=True).to_csv(dest/"short_support.csv.gz", index=False, compression=COMPRESS)
    full = full.assign(first=full.mse.where(full.lead.eq(1)), early5=full.mse.where(full.lead.le(5)),
                       late5=full.mse.where(full.lead.ge(16)))
    paired(full).to_csv(dest/"paired.csv", index=False)
    per_file = full.groupby(["panel", "rate", "file", "arm", "lead"]).mse.mean()
    curve = per_file.groupby(level=["panel", "rate", "arm", "lead"]).mean().reset_index()
    curve.to_csv(dest/"curves.csv", index=False)
    for (panel, rate), t in curve.groupby(["panel", "rate"]):
        render(t.pivot(index="lead", columns="arm", values="mse"), {k: LABELS[k] for k in TRACK},
               dest/f"{panel}_rate{rate}")
    write(dest/"receipt.json", dict(code=digest(Path(__file__)), proof=proofs,
          checkpoints={str(s): digest(OUT/str(s)/"freeze.json") for s in seeds},
          physical_leads=len(full), products={p.name: digest(p) for p in sorted(dest.iterdir()) if p.name != "receipt.json"},
          independent_confirmation_opened=0, new_native_denoises=0))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=[42])
    main(p.parse_args().seeds)
