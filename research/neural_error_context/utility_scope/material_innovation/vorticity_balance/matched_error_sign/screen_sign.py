"""Fit matched heads on the sign of a frozen Native direction."""
import argparse
import csv
import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from acquire import save
from acquire_poitiers import sha_file, write
from block_utility import LocalCoefficient
from condition_issue import RECEIPT as TANGENT, load_tangents
from condition_readout import ready, support_fields
from dynamic_action import descriptors, directions, source_scalar, update
from episode_data import Support
from load_signal import measured_fold, source_provenance
from native_opportunity import center, tiles
from observed_attention import rows as physical_rows
from overlap_features import MODES, errors, products, representations
from ridge_data import FOLDS, SCALE, fold_arrays
from run_innovations import read_json
from sampling_context.score_context import boot, gain
from scale_screen import binding
from score_external import GZIP, METRICS
from train_prefix import configure
from train_ridge import schedule

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "screen"
LOCK = ROOT / "definition.json"
INTERVALS = (120, 300)
SEED = 42
REFERENCES = (*MODES[1:], "frozen_history", "old_direction", "source_scalar",
              "native", "simple_refit", "strong_direct", "ordinary_ridge", "empirical", "fforma6")


def sign_readout(batch, direction, z, helper=None, cues=None):
    if cues is None:
        cues = representations(*errors(batch.observed.contiguous(), helper))
    q = descriptors(ready(batch, direction, "aligned", z), direction)
    return {mode: torch.cat((q, cues[mode]), 1).contiguous() for mode in MODES}


def bind():
    q = read_json(TANGENT)
    helper = Support()
    proof = dict(code=sha_file(Path(__file__)), features=sha_file(ROOT / "overlap_features.py"),
                 protocol=sha_file(ROOT / "PROTOCOL.md"), tangent=sha_file(TANGENT), target_binding=source_provenance(),
                 fixed_direction=sha_file(Path(inspect.getfile(directions))), issue=sha_file(TANGENT.parent / "issue_definition.json"),
                 old_action=sha_file(TANGENT.parent / "dynamic_action" / "receipt.json"), folds=[list(f) for f in FOLDS],
                 seed=SEED, checkpoints=list(INTERVALS), fit_arms=list(MODES), native_steps_per_forecast=q["denoises_per_window_and_variant"])
    if LOCK.exists():
        assert proof == read_json(LOCK)
    else:
        write(LOCK, proof)
    return helper


@torch.no_grad()
def prequential(blob, helper):
    """Only the archived X is accessed in this observed-to-observed replay."""
    result = []
    for sl in torch.arange(len(blob["rows"])).split(8):
        x = blob["x"][sl].cuda().contiguous()
        old, young, motion = errors(x, helper)
        a, b = old[:, :, 0], young[:, :, 0]
        candidates = {"recent": b, "aligned": products(a, b)[:, 2:4],
                      "mistimed": products(a.roll(2, dims=2), b)[:, 2:4],
                      "motion": products(motion[:, :, 0], b)[:, 2:4]}
        tile = lambda v: F.avg_pool3d(v, (1, 8, 8)).double()
        y = tile(young[:, :, 1])
        weight = y.abs()
        for arm, field in candidates.items():
            z = tile(field)
            hit = ((z.sign() == y.sign()) * weight).mean((1, 2, 3, 4))
            mass = weight.mean((1, 2, 3, 4))
            signed_skill = (z.sign() * y).mean((1, 2, 3, 4))
            raw = torch.stack((hit, mass, signed_skill), dim=1).cpu().tolist()
            for i, (h, m, s) in zip(sl.tolist(), raw):
                row = blob["rows"][i]
                result.append(dict(arm=arm, **{k: row[k] for k in ("file", "origin", "rate", "group")},
                                   hit=h, mass=m, signed_skill=s))
    result = pd.DataFrame(result)
    result.to_csv(OUT / "prequential_windows.csv", index=False)
    table = []
    for rate, frame in ((0, result), *result.groupby("rate")):
        grouped = frame.groupby(["group", "file", "arm"])[["hit", "mass", "signed_skill"]].mean()
        for arm, g in grouped.groupby("arm"):
            table.append(dict(rate=rate, arm=arm, sign_hit=float(g.hit.mean() / g.mass.mean()),
                              score=g.signed_skill.mean(), files=len(g)))
    pd.DataFrame(table).to_csv(OUT / "prequential.csv", index=False)
    print(pd.DataFrame(table).to_string(index=False), flush=True)


def initialize(z):
    return LocalCoefficient(z.shape[1]).cuda()


def verify_model(folder, order):
    proof = read_json(folder / "receipt.json")
    assert proof["lock"] == sha_file(LOCK)
    assert read_json(folder / "order.json") == order
    for label, identity in proof["products"].items():
        assert sha_file(folder / label) == identity


def fit(z, d, y, base, order, folder):
    folder.mkdir(exist_ok=True)
    if (folder / "receipt.json").exists():
        verify_model(folder, order)
        return
    torch.manual_seed(SEED)
    model = initialize(z)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=5e-4)
    log = []
    for step, ids in enumerate(order, 1):
        coefficient = model(z[ids])
        dz = update(d[ids], coefficient)
        if step == 1:
            assert dz.abs().max() == 0
        err = ((base[ids] + dz - y[ids]) / SCALE).square()
        loss = err.mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 1).item()
        interaction_grad = model[0].weight.grad[:, -12:].norm().item()
        optimizer.step()
        if step in (1, 2) or step % 20 == 0 or step in INTERVALS:
            log.append((step, loss.item(), gradient, interaction_grad, coefficient.var().item(), dz.square().mean().item(),
                        err[:, :, :1].mean().item(), err[:, :, :5].mean().item(), err[:, :, -5:].mean().item()))
        if step in INTERVALS:
            save(model.state_dict(), folder / f"step{step}.pt")
    assert np.isfinite(log).all() and log[0][2] > 0
    with (folder / "training.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(("step", "loss", "gradient", "interaction_gradient", "state_variance", "update_energy",
                    "loss_first", "loss_early5", "loss_last5"))
        w.writerows(log)
    write(folder / "order.json", order)
    write(folder / "receipt.json", dict(lock=sha_file(LOCK), params=sum(p.numel() for p in model.parameters()),
          updates=len(order), draws=sum(len(i) for i in order),
          products={x.name: sha_file(x) for x in folder.iterdir() if x.is_file()}))


@torch.no_grad()
def apply(z, d, weight, expected):
    assert sha_file(weight) == expected
    model = initialize(z)
    model.load_state_dict(torch.load(weight, map_location="cuda", weights_only=True))
    coefficient = model.eval()(z)
    return update(d, coefficient), coefficient


@torch.no_grad()
def audit_sign(batch, d, dz, coefficient):
    e = batch.target.double() - batch.anchor.double()
    phi = (tiles(center(e)) * tiles(d.double())).mean(-1).reshape(len(d), 5, 4, 4, 8).mean(2).unsqueeze(1)
    weight = phi.abs()
    hit = (coefficient.sign() == phi.sign()) * weight
    axes = (1, 2, 3, 4)
    score = torch.stack((hit.sum(axes), weight.sum(axes), (2 * e * dz).mean(axes),
                         dz.double().square().mean(axes), e.square().mean(axes),
                         (e - dz).square().mean(axes), (e - update(d, coefficient.abs() * phi.sign().float())).square().mean(axes)), dim=1)
    assert torch.allclose(score[:, 4] - score[:, 5], score[:, 2] - score[:, 3], atol=1e-12, rtol=0)
    return score.cpu().tolist()


def summary(frame, signs):
    out = []
    for rate, panel in ((0, frame), *frame.groupby("rate")):
        for step, data in panel.groupby("checkpoint"):
            for metric in METRICS:
                grouped = data.groupby(["group", "file", "arm"])[metric].mean().unstack()
                assert len(grouped) == 16
                for reference in REFERENCES:
                    out.append(dict(rate=rate, checkpoint=step, metric=metric, effect="aligned",
                                    reference=reference, **boot(grouped[["aligned", reference]], gain)))
    signs_table = []
    for (rate, step), data in pd.concat((signs, signs.assign(rate=0))).groupby(["rate", "checkpoint"]):
        for arm, entries in data.groupby("arm"):
            agg = entries.groupby(["group", "file"])[["hits", "mass", "alignment", "energy", "mse", "baseline", "oracle_sign"]].mean()
            signs_table.append(dict(rate=rate, checkpoint=step, arm=arm, **agg.mean().to_dict(),
                                    sign_hit=agg.hits.mean() / agg.mass.mean(),
                                    **boot(agg[["oracle_sign", "baseline"]], gain)))
    pd.DataFrame(signs_table).to_csv(OUT / "sign_summary.csv", index=False)
    pd.DataFrame(out).to_csv(OUT / "paired.csv", index=False)
    print(pd.DataFrame(out).query('rate==0 and checkpoint==300 and (metric=="mse" or metric=="dynamic")')
          [["metric", "reference", "effect_pct", "file_lo", "file_hi"]].to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prequential", action="store_true")
    args = parser.parse_args()
    configure()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    helper = bind()
    if args.prequential:
        from matched_modality import paths, validate
        observed, _ = paths()
        validate(observed)
        prequential(torch.load(observed, map_location="cpu", weights_only=False), helper)
        write(OUT / "prequential_receipt.json", dict(lock=sha_file(LOCK), observed=sha_file(observed), targets_read=0,
              native_denoises=0, products={x.name: sha_file(x) for x in OUT.glob("prequential*.csv")}))
        return
    blob, y, frozen = binding()
    archive = load_tangents()
    assert blob["rows"] == archive["rows"]
    leads, signs = [], []
    for fold, group in enumerate(FOLDS):
        ids = fold_arrays(blob["rows"], group)
        source, held = [measured_fold(blob, y, frozen, fold, SEED, True, part) for part in ("fit", "held")]
        directions_fold = [directions(p, {k: v[i].cuda() for k, v in archive["fields"].items()})["aligned"]
                           for p, i in zip((source, held), ids)]
        zs, zh = [sign_readout(p, d, support_fields(p.observed, helper), helper=helper)
                  for p, d in zip((source, held), directions_fold)]
        ds, dh = directions_fold
        order = schedule(list(range(len(source.rows))), SEED)[:INTERVALS[-1]]
        for mode in MODES:
            fit(zs[mode], ds, source.target, source.anchor, order, OUT / f"fold{fold}_{mode}")
        old = TANGENT.parent / "dynamic_action" / f"fold{fold}_aligned"
        previous = descriptors(ready(held, dh, "aligned", support_fields(held.observed, helper)), dh)
        old_action, _ = apply(previous, dh, old / "model.pt", read_json(old / "receipt.json")["weights"])
        scalar = source_scalar(source, ds)
        fields = {name: ref.cpu() for name, ref in held.competitors.items()}
        fields.update(frozen_history=held.anchor.cpu(), native=held.native.cpu(),
                      old_direction=(held.anchor + old_action).cpu(),
                      source_scalar=(held.anchor + scalar * center(dh)).cpu())
        for step in INTERVALS:
            for mode in MODES:
                folder = OUT / f"fold{fold}_{mode}"
                filename = f"step{step}.pt"
                dz, a = apply(zh[mode], dh, folder / filename, read_json(folder / "receipt.json")["products"][filename])
                assert dz.mean(2).abs().max() < 1e-7
                fields[mode] = (held.anchor + dz).cpu()
                keys = ("hits", "mass", "alignment", "energy", "baseline", "mse", "oracle_sign")
                for row, values in zip(held.rows, audit_sign(held, dh, dz, a)):
                    signs.append(dict(arm=mode, checkpoint=step, **{k: row[k] for k in ("file", "group", "rate", "origin")},
                                      **dict(zip(keys, values))))
            leads.extend(physical_rows(held, fields, SEED, step))
        print("holdout fold", fold, "finished", flush=True)
    raw = pd.DataFrame(leads)
    keys = ["file", "origin", "rate", "arm", "checkpoint"]
    assert not raw.duplicated([*keys, "lead"]).any() and raw.groupby(keys).lead.nunique().eq(20).all()
    raw = raw.assign(first=raw.mse.where(raw.lead.eq(1)), early5=raw.mse.where(raw.lead.le(5)),
                     late5=raw.mse.where(raw.lead.ge(16)))
    raw.to_csv(OUT / "physical_leads.csv.gz", index=False, compression=GZIP)
    signs = pd.DataFrame(signs)
    signs.to_csv(OUT / "sign_windows.csv", index=False)
    summary(raw, signs)
    write(OUT / "receipt.json", dict(lock=sha_file(LOCK), rows=len(raw), sign_rows=len(signs),
          new_denoises=0, updates=len(MODES) * len(FOLDS) * INTERVALS[-1], new_confirmation_opened=0,
          fits={p.parent.name: sha_file(p) for p in OUT.glob("*/receipt.json")},
          products={p.name: sha_file(p) for p in OUT.glob("*.csv*")}))


if __name__ == "__main__":
    main()
