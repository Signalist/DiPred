"""Learn successive orthogonal field corrections at the same frozen scalar point."""

import argparse
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from audit_coverage import write
from blend_state_model import StateReader
from fit_anchor import OUT as ANCHOR, contexts_deploy, contexts_source, packet
from fit_blend import SEEDS, STEPS, constants, draws
from fit_dynamic import setup
from fit_phase import GZIP, output_rows, save, trusted
from inspect_directions import predict, split_action
from issue_anchor import data
from kinematics_data import digest

HERE = Path(__file__).resolve().parent
OUT = HERE / "fit"
FROZEN = 42
ARMS = ("observed_signed", "observed_motion", "observed_unsigned", "native_signed", "observed_free")


class FieldReader(StateReader):
    """Use the same spatial readout while fixing the separate scalar branch."""

    def forward(self, p, ids, arm):
        style = "signed" if arm == "native_signed" else "observations"
        _, _, extra = super().forward(p, ids, style)
        return p.centre[ids] + extra, extra


def input_variant(p, arm):
    if arm == "observed_motion":
        return replace(p, signed=p.motion)
    if arm == "observed_unsigned":
        return replace(p, signed=p.signed.abs())
    if arm == "observed_free":
        return replace(p, axis=torch.zeros_like(p.axis))
    return p


@torch.no_grad()
def frozen_point(raw, fields, folder):
    p = packet(raw, fields)
    ids = np.arange(len(p.centre))
    centre = predict(p, "scalar_mix", folder / "scalar_mix", ids)
    return replace(p, centre=centre.clone())


def train(p, y, scale, schedule, path, arm, seed, identity):
    if (path / "receipt.json").exists():
        record = trusted(path, "train.csv")
        assert record["identity"] == identity and record["steps"] == len(schedule), path
        return
    path.mkdir(exist_ok=True)
    torch.manual_seed(seed)
    net = FieldReader(p.full.shape[1]).cuda()
    optim = torch.optim.AdamW(net.parameters(), lr=0.0008, weight_decay=0.001)
    start, trace = perf_counter(), []
    for step, j in enumerate(schedule, 1):
        ids = torch.as_tensor(j, device=y.device)
        result, change = net(p, ids, arm)
        e = (result - y[ids]).square().mean((1, 3, 4))
        loss = (e.mean(1) / scale[ids]).mean()
        optim.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 0.8)
        dec = net.mix[-1].weight.grad.norm()
        query = net.query[0].weight.grad.norm()
        if step == 1:
            assert torch.equal(result, p.centre[ids]) and dec > 0
        if step == 2:
            assert query > 0
        optim.step()
        trace.append([step, perf_counter() - start, *torch.stack((loss, e.mean(), e[:, 0].mean(),
                      e[:, :5].mean(), e[:, -5:].mean(), change.square().mean(), grad, dec, query)).detach().cpu().tolist()])
        if step in STEPS:
            torch.save(net.state_dict(), path / f"step{step}.pt")
    cols = ["step", "seconds", "weighted_mse", "mse", "first", "early5", "late5",
            "increment_energy", "gradient", "decoder_gradient", "query_gradient"]
    stats = pd.DataFrame(trace, columns=cols)
    assert np.isfinite(stats.to_numpy()).all()
    stats.to_csv(path / "train.csv", index=False)
    save(path, identity=identity, arm=arm, seed=seed, steps=len(schedule), parameters=sum(x.numel() for x in net.parameters()),
         new_native_denoises=0, new_confirmation_opened=0)


@torch.inference_mode()
def field_prediction(p, ids, arm, weights):
    trusted(weights.parent, weights.name)
    net = FieldReader(p.full.shape[1]).cuda().eval()
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    variant = input_variant(p, arm)
    idx = torch.as_tensor(ids, device=p.centre.device)
    return torch.cat([net(variant, part, arm)[0] for part in idx.split(18)])


def anchor_check(raw, folder):
    old = pd.read_csv(folder / "physical_leads.csv.gz")
    keys = ["domain", "panel", "file", "origin", "rate", "input_sha256", "lead"]
    same = old.loc[(old.checkpoint == 480) & (old.arm == "scalar_mix"), [*keys, "mse"]]
    new = raw.loc[(raw.checkpoint == 480) & (raw.arm == "frozen_scalar"), [*keys, "mse"]]
    paired = new.merge(same, on=keys, validate="one_to_one")
    assert len(paired) == len(new) == len(same)
    np.testing.assert_allclose(paired.mse_x, paired.mse_y, atol=2e-9, rtol=1e-5)
    return float((paired.mse_x - paired.mse_y).abs().max())


def evaluate(scope, rows, raw, p, idx, seed, folder, parent, arms, inputs):
    y = raw["y"][idx]
    centre = p.centre[idx].cpu()
    values, actions = [], []
    for checkpoint in STEPS:
        output_rows(values, rows.iloc[idx], "frozen_scalar", checkpoint, seed, centre, y, centre)
        for arm in arms:
            f = folder / arm / f"step{checkpoint}.pt"
            pred = field_prediction(p, idx, arm, f)
            terms = split_action(pred - p.centre[idx], p.axis[idx], y.cuda() - p.centre[idx])
            if arm != "observed_free":
                assert float(terms["along_energy"].max()) < 5e-13
            marks = rows.iloc[idx][["domain", "panel", "file", "origin", "rate", "fold", "input_sha256"]]
            actions.append(marks.assign(checkpoint=checkpoint, seed=seed, arm=arm, **terms))
            output_rows(values, rows.iloc[idx], arm, checkpoint, seed, pred.cpu(), y, centre)

    table = pd.DataFrame(values)
    old = trusted(parent / scope, "physical_leads.csv.gz")
    same = anchor_check(table, parent / scope)
    dir_out = folder / scope
    dir_out.mkdir(exist_ok=True)
    table.to_csv(dir_out / "physical_leads.csv.gz", index=False, compression=GZIP)
    pd.concat(actions, ignore_index=True).to_csv(dir_out / "actions.csv.gz", index=False, compression=GZIP)
    save(dir_out, seed=seed, scope=scope, velocity_anchor=old["forecast_source"], frozen_curve_agreement_max=same,
         inputs=inputs, original_files=rows.iloc[idx][["domain", "file"]].drop_duplicates().shape[0],
         new_native_denoises=0, new_confirmation_opened=0)
    print(seed, folder.name, scope, "scored", len(idx), flush=True)


def run(rows, raw, stamp, seed, fold, arms):
    parent = ANCHOR / str(FROZEN) / str(fold)
    if fold == "deployment":
        issued, parents, views = contexts_deploy(rows, raw, stamp)
        selected = np.arange(len(rows))
    else:
        issued, parents, views = contexts_source(rows, raw, stamp, fold)
        selected = np.flatnonzero(rows.fold.ne(fold))
    p = frozen_point(raw, issued, parent)
    y = raw["y"].cuda()
    scale, risk = constants(rows, p, y, selected)
    schedule = draws(rows, selected, seed)
    sample = ANCHOR / str(seed) / str(fold)
    trusted(sample, "draws.csv.gz")
    old = pd.read_csv(sample / "draws.csv.gz").source_index.to_numpy().reshape(-1, 8)
    assert np.array_equal(schedule, old)
    assert not rows.fold.iloc[schedule.ravel()].eq(fold).any()
    folder = OUT / str(seed) / str(fold)
    folder.mkdir(parents=True, exist_ok=True)
    definition = folder / "definition.json"
    write(definition, dict(scope=fold, seed=seed, scalar_seed=FROZEN, code=digest(Path(__file__)), data_stamp=stamp,
                      protocol=digest(HERE / "PROTOCOL.md"), parents=parents, parent=digest(parent / "receipt.json"),
                      fixed_scalar=digest(parent / "scalar_mix" / "step480.pt"), scales=risk,
                      unique_training_windows=len(np.unique(schedule)), schedule=digest(sample / "draws.csv.gz")))
    identity = digest(definition)
    for arm in arms:
        train(input_variant(p, arm), y, scale, schedule, folder / arm, arm, seed, identity)
        print(seed, fold, arm, "fitted", flush=True)
    for scope, r, x, bank, idx, prior in views:
        actual = p if scope == "source_balanced" else frozen_point(x, bank, parent)
        evaluate(scope, r, x, actual, idx, seed, folder, parent, arms, prior)
    save(folder, definition=identity, fits={a: digest(folder / a / "receipt.json") for a in arms},
         updates=len(schedule) * len(arms), seed=seed, fold=fold, new_native_denoises=0, new_confirmation_opened=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, choices=SEEDS, nargs="+", default=[42])
    parser.add_argument("--folds", type=int, choices=range(4), nargs="+", default=list(range(4)))
    parser.add_argument("--arms", choices=ARMS, nargs="+", default=list(ARMS))
    parser.add_argument("--deploy", action="store_true")
    args = parser.parse_args()
    setup()
    rows, raw, stamp = data("source")
    for seed in args.seeds:
        for fold in ("deployment",) if args.deploy else args.folds:
            run(rows, raw, stamp, seed, fold, tuple(dict.fromkeys(args.arms)))
