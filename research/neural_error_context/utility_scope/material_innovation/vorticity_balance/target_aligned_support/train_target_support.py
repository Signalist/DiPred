"""Fit matched residual heads without changing the previous forecast stack."""

import argparse
from pathlib import Path

import pandas as pd
import torch

from fit_cylinder_state import schedule
from issue_prefix_adapt import restore as restore_prefix
from kinematics_data import digest
from motion_controls import SEEDS
from prefix_model import context
import run_hindcast as runner
from run_innovations import read_json, write
from sequence_model import UNIT, low
from target_support_model import ARMS, SupportHead, support_states
from train_prefix import OUT as PREFIX, Panel, anchor_fields, anchor_model, configure

HERE = Path(__file__).resolve().parent
OUT = HERE / "runs"


class FrozenForecast:
    def __init__(self, seed):
        self.span = anchor_model(seed)
        self.prefix, heads = restore_prefix(seed, ("no_step",))
        self.incumbent = heads["no_step"]
        self.blends = [read_json(runner.OUT / str(seed) / "lock.json")["coefficients"][str(r)] for r in (1, 2)]

    def from_issued(self, x, a, h, b, rates, past, arms=ARMS):
        q, raw, direction, _, span_point = anchor_fields(x, a, h, b, rates, past, self.blends, self.span)
        extra, suffix = context(self.prefix, x, span_point, rates, ("no_step",))
        point, _ = self.incumbent(torch.cat((q, extra["no_step"]), dim=1),
                                  torch.cat((raw, suffix), dim=2), span_point, direction)
        spatial = [((low(v) / UNIT).asinh()) for v in (point-span_point, point-b)]
        current = torch.cat((q, extra["no_step"][:, :4], *spatial), dim=1)
        states = support_states(self.prefix, x, rates, arms)
        return current, raw, point, direction, states


class TargetPanel(Panel):
    @torch.no_grad()
    def prepare(self, frozen, arms=ARMS):
        query, raw, base, direction = [], [], [], []
        features = {arm: [] for arm in arms}
        for i in range(0, len(self.x), 8):
            sl = slice(i, i+8)
            q, r, p, d, states = frozen.from_issued(self.x[sl], self.a[sl], self.h[sl], self.b[sl],
                                                     self.rates[sl], self.past[sl], arms)
            query.append(q)
            raw.append(r)
            base.append(p)
            direction.append(d)
            for arm, values in states.items():
                features[arm].append(values)
        self.query, self.tokens, self.base, self.history = map(torch.cat, (query, raw, base, direction))
        self.reference = self.base
        self.features = {arm: torch.cat(v) for arm, v in features.items()}

    def predict(self, model, arm, ids):
        return model(self.query[ids], torch.cat((self.tokens[ids], self.features[arm][ids]), 2),
                     self.base[ids], self.history[ids])


def train(seed):
    configure()
    root = OUT / str(seed)
    root.mkdir(exist_ok=True, parents=True)
    fit, held = [TargetPanel(k, seed) for k in ("fit", "source_held")]
    frozen = FrozenForecast(seed)
    for p in (fit, held):
        p.prepare(frozen)
        p.target()
    batches = schedule(fit.idx, seed, runner.STEPS[-1])
    draws = root / "draws.csv"
    pd.DataFrame([dict(step=k, position=int(i), file=fit.idx.file.iloc[i], rate=fit.idx.rate.iloc[i])
                  for k, inds in enumerate(batches, 1) for i in inds]).to_csv(draws, index=False)
    assert digest(draws) == digest(PREFIX / str(seed) / "draws.csv")
    scales = fit.idx.assign(var=(fit.truth-fit.base).square().mean((1, 2, 3, 4)).cpu().numpy())
    scales = scales.groupby(["file", "rate"])["var"].mean().groupby("rate").mean()
    scale = fit.x.new_tensor(fit.idx.rate.map(scales).to_numpy())
    proof = dict(code=digest(Path(__file__)), protocol=digest(HERE/"PROTOCOL.md"),
                 model=digest(HERE/"target_support_model.py"),
                 previous=digest(PREFIX/str(seed)/"freeze.json"), draws=digest(draws),
                 samples_per_update=len(batches[0]), fixed_scales={str(k):v for k,v in scales.items()},
                 independent_confirmation_opened=0, new_native_denoises=0)
    lock = root/"lock.json"
    if lock.exists():
        assert read_json(lock)==proof
    else:
        write(lock, proof)
    # Reuse the established matched optimizer, step timing and physical logs.
    old_head = runner.ResidualHead
    try:
        runner.ResidualHead = SupportHead
        estimates = {arm:runner.train(arm,seed,[fit,held],batches,scale,root) for arm in ARMS}
    finally:
        runner.ResidualHead = old_head
    assert len({x["parameters"] for x in estimates.values()}) == 1
    baseline = root/"baseline.csv.gz"
    pd.DataFrame(runner.measures(held,"incumbent",held.base,0)).to_csv(
        baseline,index=False,compression={"method":"gzip","mtime":0})
    write(root/"freeze.json",dict(seed=seed,checkpoint=600,lock=digest(lock),source_baseline=digest(baseline),
          arms={k:digest(root/k/"receipt.json") for k in ARMS},new_native_denoises=0,
          independent_confirmation_opened=0))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=SEEDS,default=42)
    train(p.parse_args().seed)
