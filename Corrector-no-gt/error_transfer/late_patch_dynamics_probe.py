"""Measure signed late-rollout coefficient changes on legally reached histories."""
import json
from pathlib import Path

import pandas as pd
import torch
from torch import nn

from flow import CHECKPOINT, PROTOCOL, Native, sha
from .data import Episodes, ROOT, groups
from .local_pulse_credit import Trajectory
from .patch_coefficient_state import RANK, project
from .score_patch_coefficients import as_matrix
from .signed_field_recurrence import UNIT
from .source_patch_chart import SOURCE_ASSET
from .train_signed_field import R, partitions
from .unbounded_patch_point import load_spatial

TAG = "late_patch_dynamics_probe"
ANCHORS = (20, 180, 380, 580)
HORIZON = 600
LAG = 4
STEPS = 420
SIZE = 2048
SEED = 42
FEATURE_MODES = ("ordered", "energy_sorted", "raw_only")


def sample_cases(dataset, role):
    candidates = dataset.cases(HORIZON, "fit" if role == "fit" else "dev", SEED)
    by_file = {}
    for case in candidates:
        by_file.setdefault(case["file"], []).append(case)
    if role == "fit":
        return [case for rows in by_file.values() for case in rows[::2]]
    return candidates


def lag(x):
    return x[:, LAG:] - x[:, :-LAG]


def probe_features(history, raw, t):
    energy = history.square().mean((1, 3, 4))
    order = energy.argsort(dim=1, stable=True)
    unordered = history.gather(2, order[:, None, :, None, None].expand_as(history))
    before, after, sorted_before = (as_matrix(x) for x in (history, raw, unordered))
    n, h, _, p = after.shape
    frame = torch.arange(LAG, h, device=raw.device) / (h - 1)
    phase = frame.view(1, -1, 1, 1).expand(n, h - LAG, 1, p)
    age = torch.full_like(phase, t / HORIZON)
    inputs = {}
    for name, observed in (("ordered", before), ("energy_sorted", sorted_before)):
        feature = torch.cat((after[:, LAG:], lag(after), observed[:, LAG:], lag(observed), phase, age), dim=2)
        inputs[name] = feature.transpose(2, 3).contiguous()
    raw_mean = after.mean(dim=1, keepdim=True).expand_as(after[:, LAG:])
    raw_scale = after.std(dim=1, unbiased=False, keepdim=True).expand_as(raw_mean)
    feature = torch.cat((after[:, LAG:], lag(after), raw_mean, raw_scale, phase, age), dim=2)
    inputs["raw_only"] = feature.transpose(2, 3).contiguous()
    return inputs


@torch.inference_mode()
def collect(native, model, dataset, cases, role):
    rows, y, published, coefficients = [], [], [], []
    features = {mode: [] for mode in FEATURE_MODES}
    with Trajectory(native) as trace:
        for batch in groups(cases, 4):
            truth = dataset.load(batch, HORIZON)
            history = truth[:, :, :20].contiguous()
            for t in range(0, HORIZON, 20):
                issued, raw = trace.issue(model, None, history, t)
                if t in ANCHORS:
                    observed, native_field = ((value - native.mean) / native.std for value in (history, raw))
                    x = probe_features(observed, native_field, t)
                    target = as_matrix((truth[:, :, t + 20:t + 40] - raw) / UNIT)
                    estimate = as_matrix((issued - raw) / UNIT)
                    field, state, _ = model.parts(observed, native_field)
                    coords = state.flatten(-2)
                    torch.testing.assert_close(issued, raw + UNIT * field, rtol=0., atol=1e-7)
                    for name in features:
                        features[name].append(x[name].cpu())
                    y.append(lag(target).cpu())
                    published.append(lag(estimate).cpu())
                    coefficients.append(lag(coords).cpu())
                    rows.extend(dict(role=role, file=r["file"], condition=r["re"], origin=r["start"], t=t) for r in batch)
                history = issued
        assert trace.calls == len(cases) * (HORIZON // 20) * 4
    return (pd.DataFrame(rows), {k: torch.cat(v) for k, v in features.items()},
            torch.cat(y), torch.cat(published), torch.cat(coefficients), trace.calls)


def make_probe(width):
    head = nn.Sequential(nn.Linear(width, 64), nn.SiLU(), nn.Linear(64, 48), nn.SiLU(), nn.Linear(48, RANK))
    nn.init.zeros_(head[-1].weight)
    nn.init.zeros_(head[-1].bias)
    return head.cuda()


def fit(features, target, bases):
    # Scalar normalization statistics never read held-out trajectories.
    device = "cuda"
    generator = torch.Generator(device=device).manual_seed(SEED)
    torch.manual_seed(SEED)
    response = {k: project(q, target.cuda()).transpose(2, 3).reshape(-1, RANK) for k, q in bases.items()}
    heads, normalizers, optimizers, source = {}, {}, {}, {}
    for name, x in features.items():
        f = x.flatten(0, 2).cuda()
        center, scale = f.mean(dim=0), f.std(dim=0, unbiased=False).clamp_min(1.e-4)
        source[name] = (f - center) / scale
        normalizers[name] = (center, scale)
        for chart in response:
            torch.manual_seed(SEED)
            key = (name, chart)
            heads[key] = make_probe(f.shape[-1])
            optimizers[key] = torch.optim.AdamW(heads[key].parameters(), lr=.0025, weight_decay=.0001)
    for _ in range(STEPS):
        ids = torch.randint(len(f), (SIZE,), generator=generator, device=device)
        for (name, chart), model in heads.items():
            opt = optimizers[name, chart]
            opt.zero_grad(set_to_none=True)
            loss = (model(source[name][ids]) - response[chart][ids]).square().mean()
            loss.backward()
            opt.step()
    return heads, normalizers


@torch.inference_mode()
def score(dataset, bases, heads, normalizers):
    rows, x, y, whole, state, _ = dataset
    output = []
    power = lambda matrix: matrix.square().mean((1, 2, 3))
    physical = bases["physical"].double()
    for first in range(0, len(rows), 12):
        seq = slice(first, first + 12)
        target, released = y[seq].cuda().double(), whole[seq].cuda().double()
        actual = state[seq].cuda().double()
        physical_target = project(physical, target)
        leakage = power(physical @ (project(physical, released) - actual))
        residual_covariance = target @ target.transpose(-2, -1)
        upper = torch.linalg.eigvalsh(residual_covariance)[:, :, -RANK:].sum(-1).mean(-1) / (target.shape[2] * target.shape[3])
        for chart, basis in bases.items():
            basis = basis.double()
            coeff = project(basis, target)
            original = project(basis, released)
            summary = dict(total=power(target), capture=power(basis @ coeff), oracle=upper,
                           released_gain=power(target)-power(target-released),
                           released_in_chart_gain=power(basis @ coeff)-power(basis @ (coeff-original)),
                           explicit_state_gain=power(physical @ physical_target)-power(physical @ (physical_target-actual)),
                           complement_leakage=leakage)
            for name in x:
                center, scale = normalizers[name]
                value = heads[name, chart]((x[name][seq].cuda() - center) / scale).transpose(2, 3).double()
                summary[name + "_gain"] = power(basis @ coeff) - power(basis @ (coeff - value))
            output.append(rows.iloc[seq].assign(chart=chart, **{k: v.cpu().numpy() for k, v in summary.items()}))
    return pd.concat(output, ignore_index=True)


def summarize(out):
    measures = ["total", "capture", "oracle", "released_gain", "released_in_chart_gain",
                "explicit_state_gain", "complement_leakage", *[mode + "_gain" for mode in FEATURE_MODES]]
    files = out.groupby(["role", "chart", "t", "condition", "file"])[measures].mean()
    conditions = files.groupby(level=[0, 1, 2, 3]).mean()
    summary = conditions.groupby(level=[0, 1, 2]).mean()
    return 100 * summary.div(summary.total, axis=0)


def main():
    native = Native()
    model, ledger = load_spatial(SEED)
    src = json.loads(SOURCE_ASSET.read_text())["source_bases"]
    bases = {"physical": model.basis, "source_difference": torch.tensor(src["frame_change"], device="cuda")}
    torch.testing.assert_close(bases["physical"], torch.tensor(src["physical_residual"], device="cuda"))
    fit_source, held = partitions(Episodes("dipred", "fit"))
    roles = {"fit": fit_source, "source_selection": held, "development": Episodes("dipred", "dev")}
    data, audit = {}, {}
    for role, dataset in roles.items():
        cases = sample_cases(dataset, role)
        data[role] = collect(native, model, dataset, cases, role)
        audit[role] = dict(calls=data[role][-1], cases=[(r["file"], r["start"]) for r in cases])
        print(role, len(cases), data[role][-1], flush=True)
    torch.cuda.empty_cache()
    heads, normalizers = fit(data["fit"][1], data["fit"][2], bases)
    out = pd.concat([score(dataset, bases, heads, normalizers) for dataset in data.values()], ignore_index=True)
    output = R / f"{TAG}_windows.csv.gz"
    out.to_csv(output, index=False)
    summary = summarize(out)
    summary.to_csv(R / f"{TAG}_coverage.csv")
    weights = ROOT / "weights" / f"{TAG}.pt"
    torch.save(dict(heads={k: {n: v.cpu() for n, v in net.state_dict().items()} for k, net in heads.items()},
                    normalizers={k: tuple(x.cpu() for x in v) for k, v in normalizers.items()}), weights)
    (R / f"{TAG}_verification.json").write_text(
        json.dumps(dict(backbone=sha(CHECKPOINT), protocol=sha(PROTOCOL), code=sha(Path(__file__)),
                        rollout_model=ledger["weight"], source_basis=sha(SOURCE_ASSET), roles=audit,
                        output=sha(output), weights=sha(weights)), indent=2) + "\n"
    )
    print(summary.round(3).to_string(), flush=True)


if __name__ == "__main__":
    main()
