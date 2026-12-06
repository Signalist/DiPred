"""Learn a dense, causal residual from signed observed velocity hindcasts."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from analyze_alignment import paired, render
from direction_data import by_ref, prepare, subsets
from estimability_data import CENTRES, HERE, Support, role_identity
from fit_probe import SampleWindows
from history_basis import native_defaults
from kinematics_data import device, digest, physical
from physical_metrics import rows as physical_rows
from readout_data import FIT, VALID
from score_calibrator import METRICS, REFS
from score_directions import IDS, PRIOR
from strong_center import cache_path


ROOT = HERE / "dense"
ARMS = ("motion", "displaced", "signed")
LABELS = dict(native="Native DiPred", centre="Frozen centre", motion="Observed motion",
              displaced="Displaced hindcast error", signed="Signed hindcast error")
KEYS = ["centre", "role", "domain", "file", "rate", "arm"]


class DenseHead(nn.Module):
    def __init__(self, width=16):
        super().__init__()
        self.context = nn.Conv2d(16, width, 5, padding=2, stride=2)
        self.query = nn.Conv3d(12, width, (1, 5, 5), padding=(0, 2, 2), stride=(1, 2, 2))
        self.mixes = nn.ModuleList(nn.Conv3d(width, width, (3, 3, 3), padding=(0, 1, 1))
                                   for _ in range(2))
        self.decode = nn.Conv3d(width * 2, 8, 1)
        nn.init.zeros_(self.decode.weight)
        nn.init.zeros_(self.decode.bias)

    def forward(self, x, support, scale, return_state=False):
        now = F.silu(self.query(x))
        hidden = now + F.silu(self.context(support))[:, :, None]
        for fn in self.mixes:
            hidden = hidden + F.silu(fn(F.pad(hidden, (0, 0, 0, 0, 2, 0))))
        coded = self.decode(torch.cat((now, hidden), 1)).transpose(1, 2)
        delta = F.pixel_shuffle(coded, 2).transpose(1, 2).float() * scale
        return (delta, hidden) if return_state else delta


def sample_scale(obs):
    recently = obs[:, :, -9:]
    motion = recently.diff(dim=2).square().mean((1, 2, 3, 4), keepdim=True).sqrt()
    spread = (recently - recently.mean(2, keepdim=True)).square().mean(
        (1, 2, 3, 4), keepdim=True).sqrt()
    return torch.maximum(motion, spread * .2).clamp_min(3e-6)


def design(obs, query, base, condition, context):
    scale = sample_scale(obs)
    last = obs[:, :, -1:]
    cur_motion = last - obs[:, :, -5:-4]
    elapsed = torch.linspace(.05, 1, 20, device=obs.device)[None, None, :, None, None]
    broadcast = torch.ones_like(base[:, :1])
    sequence = (query - base, query - torch.cat((last, query[:, :, :-1]), dim=2),
                base - last, base - torch.cat((last, base[:, :, :-1]), dim=2),
                cur_motion.expand_as(base))
    f = torch.cat([*(v.div(scale).asinh() for v in sequence), broadcast * elapsed,
                   broadcast * condition[:, None, None, None, None]], dim=1)
    observed_movement = obs[:, :, -5:].diff(dim=2)
    state = torch.cat((observed_movement, context), 1).div(scale).asinh().flatten(1, 2)
    return f, state, scale


@torch.inference_mode()
def support_error(obs, support):
    forecast, _ = support.forecasts(obs[:, :, :16].contiguous())
    return obs[:, :, 16:] - forecast


def condition_field(arm, x, error):
    v = x[:, :, -5:].diff(dim=2) if arm == "motion" else error
    return v.roll((8, 16), dims=(-2, -1)) if arm == "displaced" else v


@torch.no_grad()
def dataset(roles, support):
    stored = {}
    meta = []
    for role in roles:
        raw = prepare(role)
        ix = subsets(raw, role)
        archive = torch.load(cache_path(role), map_location="cpu")
        rows = [raw["meta"][k] for k in ix]
        assert archive["meta"] == rows
        meta.extend(rows)
        terms = by_ref(raw["refs"][ix])
        obs = raw["x"][ix].float()
        err = torch.cat([support_error(x.cuda(), support).cpu() for x in obs.split(24)])
        pieces = dict(x=obs, y=raw["y"][ix].float(), q=terms["native"],
                      strong_H=physical(archive["center"]), ordinary_logit=terms["ordinary_logit"], error=err)
        for k, v in pieces.items():
            stored.setdefault(k, []).append(v.cuda())
        print("packed dense", role, len(rows), flush=True)
    return pd.DataFrame(meta), {k: torch.cat(v) for k, v in stored.items()}


def batch(data, ids, arm, centre_index=None):
    x, y, q = (data[k][ids] for k in ("x", "y", "q"))
    error = data["error"][ids]
    if centre_index is None:
        condition = torch.arange(2, device=x.device).repeat_interleave(len(x)).float()
        base = torch.cat([data[mode][ids] for mode in CENTRES])
        x, y, q, error = (v.repeat(2, 1, 1, 1, 1) for v in (x, y, q, error))
    else:
        base = data[CENTRES[centre_index]][ids]
        condition = x.new_full((len(x),), centre_index)
    seq, state, scale = design(x, q, base, condition, condition_field(arm, x, error))
    return base, y, seq, state, scale


def progress(loss, gradient, delta, residual, internal):
    with torch.no_grad():
        by_frame = residual.square().mean((0, 1, 3, 4))
        return dict(loss=float(loss), gradient=float(gradient), mse=float(by_frame.mean()),
                    first=float(by_frame[0]), early5=float(by_frame[:5].mean()),
                    late5=float(by_frame[-5:].mean()), correction_energy=float(delta.square().mean()),
                    state_variance=float(internal.float().var(dim=1).mean()))


def train(frame, pack, arm, seed, steps, root, loss_scale):
    folder = root / str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    net = DenseHead().cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=.0015, weight_decay=.0005)
    pool = SampleWindows(frame, np.arange(len(frame)), seed)
    sequence = hashlib.sha256()
    output = []
    for step in range(steps):
        draw = pool.draw()[::4]
        sequence.update(draw.tobytes())
        base, y, x, state, scale = batch(pack, draw, arm)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            d, hid = net(x, state, scale, return_state=True)
        residual = base + d - y
        divisor = scale if loss_scale is None else loss_scale
        loss = (residual / divisor).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 3)
        opt.step()
        row = progress(loss, grad, d, residual, hid)
        output.append(dict(step=step, **row))
        if step in (0, steps - 1) or (step + 1) % 100 == 0:
            print(arm, seed, step + 1, round(float(loss), 5), flush=True)
    assert output[0]["correction_energy"] == 0 and output[1]["correction_energy"] > 0
    path = folder / f"{arm}.pt"
    weights = {k: w.cpu() for k, w in net.state_dict().items()}
    torch.save(weights, path)
    pd.DataFrame(output).to_csv(folder / f"{arm}_training.csv", index=False)
    record = dict(weight=digest(path), steps=steps, seed=seed, windows=len(frame),
                  sample_hash=sequence.hexdigest(), trainable=sum(p.numel() for p in net.parameters()),
                  checkpoint="fixed_final", cached_single_native=True, loss_scale=loss_scale)
    (folder / f"{arm}.json").write_text(json.dumps(record, indent=2) + "\n")
    return net.eval(), record


@torch.inference_mode()
def score(frame, pack, models, seed):
    out = []
    for j in range(0, len(frame), 12):
        ix = np.arange(j, min(j + 12, len(frame)))
        for k, label in enumerate(CENTRES):
            names = [dict(row, centre=label, seed=seed) for row in frame.iloc[ix].to_dict("records")]
            base, y = pack[label][ix], pack["y"][ix]
            out.extend(physical_rows(names, "centre", base, y, base))
            for arm, (net, _) in models.items():
                _, _, x, state, scale = batch(pack, ix, arm, centre_index=k)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    d = net(x, state, scale)
                out.extend(physical_rows(names, arm, base + d, y, base))
    return pd.DataFrame(out)


def reports(raw, seed, output):
    root = output / str(seed)
    assert not raw.duplicated(IDS + ["centre", "arm", "lead"]).any()
    raw.to_csv(root / "physical_leads.csv.gz", index=False)
    prior = pd.read_csv(PRIOR, low_memory=False)
    ref = prior[prior.arm.isin(REFS) & prior.seed.eq(42)].drop(columns="seed")
    core = raw[raw.arm.eq("centre")][IDS + ["centre", "lead"]]
    merged = pd.concat([raw, core.merge(ref, on=IDS + ["lead"], validate="many_to_many")])
    fields = list(METRICS[:5]) + ["energy", "dot", "fluctuation", "fluct_corr"]
    grouped = merged.groupby(KEYS)[fields].mean()
    for key, ready in (("first", merged.lead.eq(1)), ("early5", merged.lead.le(5)), ("late5", merged.lead.ge(16))):
        grouped[key] = merged[ready].groupby(KEYS).mse.mean()
    files = grouped.reset_index()
    files.to_csv(root / "files.csv.gz", index=False)
    results = []
    for centre, data in files.groupby("centre"):
        pieces = [("all_domains", data), *data.groupby("domain")]
        for cohort, rows in pieces:
            for a in ARMS:
                for ref in (*ARMS, "centre", "strong_H", "ordinary_logit", "empirical",
                            "simple_refit", "native", "strong_direct"):
                    if a == ref or ref not in set(rows.arm):
                        continue
                    for metric in (METRICS if a == "signed" else ("mse",)):
                        if v := paired(rows, metric, "arm", a, ref):
                            results.append(dict(centre=centre, cohort=cohort, arm=a, reference=ref,
                                                metric=metric, **v))
    pd.DataFrame(results).to_csv(root / "paired.csv", index=False)
    curve = merged.groupby(KEYS + ["lead"]).mse.mean().groupby(
        level=["centre", "domain", "rate", "arm", "lead"]).mean().reset_index()
    curve.to_csv(root / "curves.csv", index=False)
    for (centre, domain, rate), group in curve.groupby(["centre", "domain", "rate"]):
        if domain in ("source", "numerical_cylinder"):
            pivot = group[group.arm.isin(LABELS)].pivot(index="lead", columns="arm", values="mse")
            render(pivot, LABELS, root / f"{centre}_{domain}_r{rate}")


def run(seed, steps, root, fixed_scale):
    device()
    native_defaults()
    support = Support()
    train_frame, train_data = dataset(FIT, support)
    valid_frame, valid_data = dataset(VALID, support)
    assert set(zip(train_frame.domain, train_frame.file)).isdisjoint(zip(valid_frame.domain, valid_frame.file))
    division = float(sample_scale(train_data["x"]).median()) if fixed_scale else None
    if fixed_scale:
        assert division > 3e-6
        print("common fixed training velocity scale", division, flush=True)
    models = {a: train(train_frame, train_data, a, seed, steps, root, division) for a in ARMS}
    assert len({info["sample_hash"] for _, info in models.values()}) == 1
    raw = score(valid_frame, valid_data, models, seed)
    reports(raw, seed, root)
    (root / str(seed) / "receipt.json").write_text(json.dumps(dict(
        code=digest(Path(__file__)), seed=seed, models={k: info for k, (_, info) in models.items()},
        rows=len(raw), fit_windows=len(train_frame), validation_windows=len(valid_frame),
        data={r: role_identity(r) for r in FIT + VALID}, new_native_calls=0,
        target="physical_velocity_minus_fixed_centre", cut=16, loss_velocity_scale=division,
    ), indent=2) + "\n")
    print("completed dense screen", seed, len(raw), "rows", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--output", type=Path, default=ROOT)
    p.add_argument("--fixed-scale", action="store_true")
    args = p.parse_args()
    run(args.seed, args.steps, args.output, args.fixed_scale)
