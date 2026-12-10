"""Matched neural signed projection readouts on full and held-condition fits."""
import argparse
import hashlib
import json
from collections import Counter
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from kinematics_data import CACHE, HERE, FIT, VALID, data, device, digest

ARMS = ("base", "kinematic", "displaced", "history")
SCOPES = ("all", "cylinder_low", "cylinder_high", "matched_count", "cylinder_absent", "fsi_absent")
CYL = "numerical_cylinder"
FSI = "numerical_fsi"
LOW, HIGH = 3913.5, 8835.5
GROUP = ["role", "domain", "rate"]
FILE = GROUP + ["file"]


class ProjectionProbe(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Conv3d(36, 32, 1)
        self.filtered = nn.Conv3d(32, 32, (3, 1, 1), groups=32)
        self.local = nn.Conv3d(32, 32, (1, 3, 3), padding=(0, 1, 1))
        self.out = nn.Conv3d(32, 1, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, inputs, unit):
        hidden = F.silu(self.embed(inputs))
        memory = F.silu(self.filtered(F.pad(hidden, (0, 0, 0, 0, 2, 0))))
        state = F.silu(self.local(hidden + memory))
        coefficient = 2 * torch.tanh(self.out(state)[:, 0])
        return coefficient * unit, state


def metadata(roles, packs):
    return pd.concat([pd.DataFrame(packs[r]["meta"]) for r in roles], ignore_index=True)


def join(roles, packs):
    keys = [f"{axis}_{key}" for axis in ("native", "history") for key in ("base", "extra", "unit", "signed")]
    return {k: torch.cat([packs[r][k] for r in roles]).cuda() for k in ["risk"] + keys}


def targets(frame, scope):
    domain = frame.domain
    if scope in ("all", "matched_count"):
        return np.ones(len(frame), dtype=bool)
    if scope == "cylinder_absent":
        return domain.eq(CYL).to_numpy()
    if scope == "fsi_absent":
        return domain.eq(FSI).to_numpy()
    numbers = pd.to_numeric(frame.group, errors="coerce")
    band = numbers.le(LOW) if scope == "cylinder_low" else numbers.ge(HIGH)
    return (domain.eq(CYL) & band).to_numpy()


def count_exclusion(frame):
    removed = np.zeros(len(frame), dtype=bool)
    for role, goal in (("sim_fit", 14), ("sim_validation", 2)):
        sub = frame[frame.role.eq(role) & ~frame.domain.eq(CYL)]
        candidates = sub.groupby(["domain", "file"]).size().to_dict()
        assert set(candidates.values()) in (set(), {8}), role
        if not candidates:
            continue
        remaining = Counter(k[0] for k in candidates)
        key = lambda k: hashlib.sha256(f"observed-kinematics-count/{role}/{k[0]}/{k[1]}".encode()).hexdigest()
        discard = set()
        for domain, file in sorted(candidates, key=key):
            if len(discard) < goal and remaining[domain] > 3:
                discard.add((domain, file))
                remaining[domain] -= 1
        assert len(discard) == goal
        removed[sub.index] = [(d, f) in discard for d, f in zip(sub.domain, sub.file)]
    return removed


def retained(frame, scope):
    if scope == "all":
        return np.arange(len(frame))
    removed = count_exclusion(frame) if scope == "matched_count" else targets(frame, scope)
    return np.flatnonzero(~removed)


def batch(pack, ids, arm):
    axis = "history" if arm == "history" else "native"
    v = pack[f"{axis}_base"][ids]
    sign = pack[f"{axis}_extra"][ids]
    if arm == "base":
        sign = torch.zeros_like(sign)
    elif arm == "displaced":
        sign = sign.roll((1, 2), dims=(2, 3))
    features = torch.cat((v, sign), -1).movedim(-1, 1).contiguous().float()
    return features, pack[f"{axis}_unit"][ids], pack[f"{axis}_signed"][ids]


class SampleWindows:
    def __init__(self, frame, ids, seed):
        self.rng = np.random.default_rng(seed)
        self.pools = []
        for _, scope in frame.iloc[ids].groupby(GROUP, sort=True):
            files = [part.index.to_numpy() for _, part in scope.groupby("file")]
            self.pools.append(files)

    def draw(self):
        out = []
        for r in self.rng.choice(len(self.pools), size=6):
            files = self.pools[r]
            for i in self.rng.choice(len(files), size=4, replace=len(files)<4):
                out.append(self.rng.choice(files[i]))
        return np.asarray(out)


def relative_energy(m, table):
    risk = table.assign(mse=m).groupby(FILE)[["mse", "prior"]].mean().groupby(level=[0, 1, 2]).mean()
    return float(np.log(risk.mse.clip(1e-13) / risk.prior.clip(1e-13)).mean())


@torch.no_grad()
def measure(net, pack, frame, ids, arm):
    net.eval()
    output = []
    for start in range(0, len(ids), 24):
        j = ids[start:start + 24]
        features, unit, signed = batch(pack, j, arm)
        y, _ = net(features, unit)
        output.append((pack["risk"][j] + (y.square() - 2*y*signed).mean((1, 2, 3))).cpu().numpy())
    return relative_energy(np.concatenate(output), frame.iloc[ids])


def train(scope, arm, seed, steps, tr, va, training, validation, receipts):
    torch.manual_seed(seed)
    model = ProjectionProbe().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.0005)
    fit_ids, val_ids = (retained(frame, scope) for frame in (training, validation))
    val = validation.assign(prior=va["risk"].cpu().numpy())
    train_prior = training.assign(prior=tr["risk"].cpu().numpy())
    group_risk = train_prior.iloc[fit_ids].groupby(FILE).prior.mean().groupby(level=[0,1,2]).mean().to_dict()
    weights = torch.tensor([max(1e-9, group_risk.get(x, 1.)) for x in training[GROUP].itertuples(index=False, name=None)],
                           device="cuda", dtype=torch.float32)
    sampler = SampleWindows(training, fit_ids, seed)
    run = HERE / scope
    run.mkdir(exist_ok=True)
    total = sum(p.numel() for p in model.parameters())
    name = f"{arm}_{seed}_{steps}"
    out = run / (name + ".pt")
    best = float("inf")
    selected = None
    checkpts = []
    trace = []
    sampling_hash = hashlib.sha256()
    t0 = time.monotonic()
    for i in range(steps + 1):
        if i % 150 == 0:
            score = measure(model, va, val, val_ids, arm)
            checkpts.append(dict(update=i, validation_relative_log_mse=score))
            if score < best:
                torch.save(dict(weights=model.state_dict(), seed=seed, arm=arm, scope=scope,
                                steps=steps, selected=i, score=score, params=total), out)
                best, selected = score, i
            print(scope, arm, i, f"{score:.7f}", f"{time.monotonic()-t0:.1f}s", flush=True)
        if i == steps:
            break
        model.train()
        ids = sampler.draw()
        sampling_hash.update(ids.tobytes())
        feature, unit, signed = batch(tr, ids, arm)
        amplitude, state = model(feature, unit)
        energy = amplitude.square()
        term = energy - 2 * signed * amplitude
        window = tr["risk"][ids] + term.mean((1, 2, 3))
        loss = (term.mean((1, 2, 3))/weights[ids]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 3.)
        body = model.embed.weight.grad.norm()
        actual = dict(update=i, physical_mse=window.mean(), increment_energy=energy.mean(),
                      physical_excess1=term[:, 0].mean(), physical_excess5=term[:, :5].mean(),
                      physical_excess_late5=term[:, -5:].mean(), signed_alignment=(amplitude*signed).mean(),
                      state_std=state.std(), grad_norm=grad, body_grad_norm=body, scaled_excess_loss=loss,
                      max_amplitude=amplitude.abs().amax())
        floats = {k: a.detach().cpu().item() for k, a in actual.items() if k != "update"}
        assert np.isfinite(list(floats.values())).all()
        trace.append(dict(update=i, **floats))
        opt.step()
    assert trace[0]["max_amplitude"] == 0 and max(c["body_grad_norm"] for c in trace[1:5]) > 0
    summary = dict(arm=arm, scope=scope, fit=len(fit_ids), validation=len(val_ids), parameters=total, updates=steps,
                   seed=seed, selected=selected, checkpoint=digest(out), data=receipts,
                   code=digest(__import__("pathlib").Path(__file__)), matched_sampler=sampling_hash.hexdigest())
    out.with_suffix(".json").write_text(json.dumps(summary, indent=2)+"\n")
    pd.DataFrame(trace).merge(pd.DataFrame(checkpts), on="update", how="outer").to_csv(
        run / (name + "_training.csv"), index=False)
    if arm == ARMS[0]:
        files = []
        for label, frame, ids in (("fit", training, fit_ids), ("select", validation, val_ids)):
            p = frame.assign(retained=frame.index.isin(ids))
            files.append(p.groupby(["role", "domain", "file", "group", "retained"], dropna=False)
                         .size().reset_index(name="windows").assign(fold=label))
        pd.concat(files).to_csv(run / "fit_scope.csv", index=False)


def run(scopes, arms, seeds, steps):
    device()
    torch.backends.cuda.matmul.allow_tf32 = False
    packs = {r: data(r) for r in FIT + VALID}
    receipts = {r: packs[r]["receipt"] for r in packs}
    scopes_fit, scopes_val = (metadata(r, packs) for r in (FIT, VALID))
    tr, va = (join(r, packs) for r in (FIT, VALID))
    del packs
    for scope in scopes:
        for seed in seeds:
            for arm in arms:
                train(scope, arm, seed, steps, tr, va, scopes_fit, scopes_val, receipts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scopes", nargs="+", choices=SCOPES, default=SCOPES)
    p.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    p.add_argument("--steps", type=int, default=1200)
    a = p.parse_args()
    run(a.scopes, a.arms, a.seeds, a.steps)
