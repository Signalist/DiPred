"""Test whether decoder patch directions omitted by the local head reveal signed temporal error."""
import argparse
import math
import time

import pandas as pd
import torch
import torch.nn.functional as F

from .data import Episodes, ROOT, groups
from .inflow_observability import Observer
from .refinement_response import seeds_for
from .single_diffusion import sample_seed
from wake_audit.evaluate import configure


# Each comparison uses the same strong trajectory, target, and regularization.
ARMS = {
    "field": ("context", "visible"),
    "field_pair": ("context", "visible", "previous_visible"),
    "field_delta": ("context", "visible", "field_change"),
    "initial": ("context", "visible", "initial"),
    "current": ("context", "visible", "hidden"),
    "innovation": ("context", "visible", "change"),
    "pair": ("context", "visible", "hidden", "change"),
}
DEPTH = 3


def asset(seed, training="zero"):
    tag = "" if training == "zero" else "_mixed"
    return ROOT / "weights" / f"decoder_error_state{tag}_s{seed}.pt"


def temporal_basis(device):
    times = torch.arange(20, device=device) + .5
    rates = torch.arange(1, DEPTH + 1, device=device)[:, None]
    return (2. / 20) ** .5 * torch.cos(math.pi / 20 * rates * times)


def contrasts(field, basis):
    return torch.einsum("bctyx,kt->bckyx", field, basis).flatten(1, 2)


class DecoderState:
    def __init__(self):
        self.base = Observer()
        head = self.base.gain.path.native.native.net.net.out
        w = head.weight.detach().flatten(1).double()
        if w.shape != (40, 432) or int(torch.linalg.matrix_rank(w)) != 40:
            raise RuntimeError("expected 40 independent rows in the frozen 3x3 head")
        self.rows = torch.linalg.qr(w.T, mode="reduced")[0].float().contiguous()
        projected = w - (w @ self.rows.double()) @ self.rows.double().T
        self.head_relative_error = float(projected.norm() / w.norm())
        self.precise_rows = self.rows.double()
        self.basis = temporal_basis(w.device)
        self.head = head

    def begin(self, x, horizon, excluded=None):
        self.x = x
        self.base.gain.begin(x, horizon, "ordered", excluded)

    def issue(self, t, noise=None):
        h = self.base.gain.path.strong.h
        captures = []
        calls = 0

        def last_input(module, args, output):
            nonlocal calls
            calls += 1
            if calls % 4 == 0:
                captures.append(args[0])

        hook = self.head.register_forward_hook(last_input)
        try:
            p, f = self.base.gain.predict(t, noise, "full")
        finally:
            hook.remove()
        if calls != 4 * (1 if noise is None else len(h)):
            raise RuntimeError("unexpected native evaluation count")
        self.calls = 4
        p = self.base.gain.release(t, p, f, "speed_lead", self.base.w, "full")
        b = self.base.gain.path.native.field
        hidden = torch.cat(captures) if len(captures) > 1 else captures[0]
        if not t:
            self.initial = hidden
        else:
            self.fields = (h, p, b, hidden, self.prev_b, self.prev_hidden)
        self.prev_b, self.prev_hidden = b, hidden
        return p

    def velocity_change(self, h, p, b, last_b):
        corrected_change = p - h
        return torch.cat(((b - last_b).flatten(1, 2), corrected_change.mean(2),
                          contrasts(corrected_change, self.basis)), 1)

    def design(self, t, indices, keys):
        h, p, b, hidden, last_b, last_hidden = self.fields
        batch, _, ny, nx = hidden.shape
        iy, ix = indices // nx, indices % nx

        def centers(v):
            return v.flatten(2).index_select(-1, indices).transpose(1, 2)

        def patches(v):
            # Channel-major, kernel-row, kernel-column, as in Conv2d.weight.
            pad = F.pad(v, (1, 1, 1, 1))
            ids = torch.stack([(iy + j) * (nx + 2) + ix + i
                               for j in range(3) for i in range(3)])
            z = pad.flatten(2).index_select(-1, ids.flatten())
            return z.reshape(batch, v.size(1) * 9, -1).transpose(1, 2).contiguous()

        def omitted(v):
            z = patches(v)
            return (z.double() - (z.double() @ self.precise_rows) @ self.precise_rows.T).float()

        coords = torch.stack((torch.ones_like(ix), ix / 63, iy / 31,
                              torch.full_like(ix, t) / (80 + t)), -1)
        parts = [centers(torch.cat((v.mean(2), contrasts(v, self.basis)), 1))
                 for v in (self.x, h, p, b)]
        z = {"context": torch.cat(parts + [coords.expand(batch, -1, -1)], -1)}
        z["visible"] = patches(b.flatten(1, 2))
        if "previous_visible" in keys:
            z["previous_visible"] = patches(last_b.flatten(1, 2))
        if "field_change" in keys:
            z["field_change"] = patches(self.velocity_change(h, p, b, last_b))
        if "initial" in keys:
            z["initial"] = omitted(self.initial)
        if "hidden" in keys:
            z["hidden"] = omitted(hidden)
        if "change" in keys:
            z["change"] = omitted(hidden - last_hidden)
        return z


class Gram:
    def __init__(self):
        self.stats = {}

    def add(self, z, y, mass):
        for name, keys in ARMS.items():
            block = torch.cat([z[k] for k in keys] + [y], -1)
            b = (block * mass[:, None, None].sqrt()).flatten(0, 1)
            b = b.double()
            moment = b.T @ b
            if name not in self.stats:
                self.stats[name] = moment.double()
            else:
                self.stats[name] += moment


def fit_coefficients(cov):
    n = 4 * DEPTH
    xx, xy = cov[:-n, :-n], cov[:-n, -n:]
    norms = xx.diag().clamp_min(xx.diag().max() * 1.e-12).sqrt()
    normal = xx / norms[:, None] / norms
    # Use a common ridge after scaling each column, including the two controls.
    coef = torch.linalg.solve(normal + .06 * torch.eye(len(xx), device=xx.device,
                                                       dtype=xx.dtype), xy / norms[:, None])
    return coef / norms[:, None]


def calibrate(coef, cov, offset):
    n = 4 * DEPTH
    xx = cov[:-n, :-n]
    xy = cov[:-n, -n:][:, offset:offset+2*DEPTH]
    alignment = (xy * coef).sum()
    energy = (coef * (xx @ coef)).sum()
    return (alignment / energy.clamp_min(1.e-20)).clamp(0., 1.)


def locations(model, count, phase):
    g = torch.Generator().manual_seed(phase)
    return torch.randperm(2048, generator=g)[:count].to(model.rows.device)


def collect_fit(seed, training="zero"):
    tic = time.perf_counter()
    model, ds = DecoderState(), Episodes("dipred", "fit")
    rows = ds.cases(200, "fit", seed)
    regimes = sorted({r["re"] for r in rows})
    reserved = set(regimes[1::3])
    counts = pd.Series([r["re"] for r in rows]).value_counts().to_dict()
    stats = []
    for role in ("fit", "cal"):
        bank = Gram()
        subset = [r for r in rows if (r["re"] in reserved) == (role == "cal")]
        keys = set().union(*ARMS.values())
        ordered = [(subset, None)]
        if training == "mixed":
            # Half the origins in every source file use a Gaussian start. Each
            # release still follows exactly one actual, separately seeded path.
            ordered = []
            for parity in (0, 1):
                selected = []
                for file in sorted({r["file"] for r in subset}):
                    file_rows = sorted((r for r in subset if r["file"] == file), key=lambda r:r["start"])
                    selected.extend(file_rows[parity::2])
                ordered.append((selected, 51317+seed if parity else None))
        batches = [(batch,noise) for releases,noise in ordered for batch in groups(releases,5)]
        for batch,noise in batches:
            s = ds.load(batch, 200)
            model.begin(s[:, :, :20].contiguous(), 200, [r["group"] for r in batch])
            mass = s.new_tensor([1 / counts[r["re"]] for r in batch])
            for t in range(0, 200, 20):
                p = model.issue(t,seeds_for(batch,noise,t))
                if not t:
                    continue
                first = batch[0]
                idx = locations(model, 96, sample_seed(seed, first["file"], first["start"], t))
                z = model.design(t, idx, keys)
                e = s[:, :, 20+t:40+t] - p
                ac = p - p.mean(2, keepdim=True)
                signed = perpendicular(e, ac)
                both = torch.cat([contrasts(v, model.basis) for v in (e, signed)], 1)
                target = both.flatten(2).index_select(-1, idx).transpose(1, 2)
                bank.add(z, target, mass)
        stats.append(bank.stats)
        print("decoder", seed, role, len(subset), round(time.perf_counter() - tic, 1), flush=True)
    weights = {}
    for name in ARMS:
        w = fit_coefficients(stats[0][name])
        for offset, suffix in ((0, ""), (2*DEPTH, "_dir")):
            part = w[:, offset:offset+2*DEPTH]
            gain = calibrate(part, stats[1][name], offset)
            weights[name+suffix] = {"coef": part.float().cpu(), "gain": float(gain)}
    torch.save(dict(weights=weights, seed=seed, training=training, reserved=sorted(reserved),
                    fit_files=sorted({r["file"] for r in rows if r["re"] not in reserved}),
                    calibration_files=sorted({r["file"] for r in rows if r["re"] in reserved}),
                    head_relative_error=model.head_relative_error, seconds=time.perf_counter()-tic),
               asset(seed,training))
    print("decoder gains", seed, {k: v["gain"] for k,v in weights.items()}, flush=True)


def perpendicular(v, axis):
    dot = (v * axis).sum((2, 3, 4), keepdim=True)
    energy = axis.square().sum((2, 3, 4), keepdim=True).clamp_min(1.e-20)
    return v - axis * (dot / energy)


def features_for(name):
    return ARMS[name.split("_dir")[0]]


def prediction(z, name, weights, basis, ac):
    rule = weights[name]
    coef = torch.cat([z[k] for k in features_for(name)], -1).double() @ rule["coef"].double()
    coeff = coef.float().transpose(1, 2).reshape(len(coef), 2, DEPTH, 32, 64)
    change = torch.einsum("bckyx,kt->bctyx", coeff, basis) * rule["gain"]
    return perpendicular(change, ac) if name.endswith("_dir") else change


def score(seed, horizon, noise, policy, training="zero"):
    model, ds = DecoderState(), Episodes("dipred", "dev")
    weights = torch.load(asset(seed,training), map_location="cuda")["weights"]
    names = tuple(weights) if policy == "common" else (policy,)
    keys = set().union(*(features_for(k) for k in names))
    idx = torch.arange(2048, device="cuda")
    rows = []
    for batch in groups(ds.cases(horizon, "dev"), 4):
        s = ds.load(batch, horizon)
        model.begin(s[:, :, :20].contiguous(), horizon)
        for t in range(0, horizon, 20):
            p = model.issue(t, seeds_for(batch, noise, t))
            z = model.design(t, idx, keys) if t else None
            pac = p - p.mean(2, keepdim=True)
            deltas = {k: prediction(z, k, weights, model.basis, pac) if t else torch.zeros_like(p) for k in names}
            if policy != "common":
                model.base.gain.path.strong.h = (p + deltas[policy]).contiguous()
            # Read scoring truth after the deployment update.
            e = s[:, :, 20+t:40+t] - p
            ac = e - e.mean(2, keepdim=True)
            for name, d in deltas.items():
                axes = (1, 2, 3, 4)
                direction = perpendicular(d, pac)
                frame = ((e-d).square().mean((1,3,4))).cpu().tolist()
                vals = torch.stack((e.square().mean(axes), ac.square().mean(axes),
                                   (2*d*e-d.square()).mean(axes), d.square().mean(axes),
                                   (2*direction*e-direction.square()).mean(axes),
                                   (ac-d).square().mean(axes), d.mean(2).abs().amax((1,2,3))), 1).cpu().tolist()
                for r, v, fr in zip(batch, vals, frame):
                    rows.append(dict(file=r["file"], condition=r["re"], start=r["start"], t=t, arm=name,
                                     base_mse=v[0], base_ac=v[1], direct=v[2], energy=v[3], orthogonal_direct=v[4],
                                     ac_mse=v[5], max_time_mean=v[6], mse=sum(fr)/20, **{f"mse_{i+1}":a for i,a in enumerate(fr)}))
    df = pd.DataFrame(rows)
    tag = "zero" if noise is None else str(noise)
    variant = "" if training=="zero" else "_mixed"
    path = ROOT / "results/matched" / f"decoder_error{variant}_dev_{horizon}_s{seed}_{tag}_{policy}.csv.gz"
    df.to_csv(path, index=False)
    stats = df[df.t >= 20].groupby(["arm","condition","file"])[["mse","direct","orthogonal_direct"]].mean()
    print(stats.groupby(["arm","condition"]).mean().groupby("arm").mean(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("fit", "score"))
    p.add_argument("--training", choices=("zero","mixed"), default="zero")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--horizon", type=int, default=200)
    p.add_argument("--noise-seed", type=int)
    p.add_argument("--policy", choices=("common", *ARMS, *(k+"_dir" for k in ARMS)), default="common")
    args = p.parse_args()
    configure("cuda")
    with torch.inference_mode():
        if args.task == "fit":
            collect_fit(args.seed,args.training)
        else:
            score(args.seed, args.horizon, args.noise_seed, args.policy, args.training)
