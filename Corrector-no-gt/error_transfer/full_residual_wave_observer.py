"""Learn large-scale physical wave evolution from the jointly observed velocity fields of a single prefix."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from flow import sha
from .data import Episodes, ROOT
from .full_residual_spatial_response import cosine_basis
from .full_residual_train import atomic_save
from wake_audit.evaluate import configure


class CoarseGrid(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("y", cosine_basis(32, "cpu")[:9].float())
        self.register_buffer("x", cosine_basis(64, "cpu")[:17].float())
        ky = torch.arange(9)[:, None] / 64
        kx = torch.arange(17)[None, :] / 128
        self.register_buffer("mask", ky.square() + kx.square() <= (1/8)**2)
        self.n_coeff = 2 * int(self.mask.sum())

    def encode(self, v):
        # [batch, velocity, time, y, x] -> [batch, time, velocity * modes]
        a = self.y @ v.transpose(1, 2) @ self.x.T
        return a[..., self.mask].flatten(2)

    def decode(self, coeffs):
        n, t, _ = coeffs.shape
        a = coeffs.new_zeros(n, t, 2, 9, 17)
        a[..., self.mask] = coeffs.reshape(n, t, 2, -1)
        return (self.y.T @ a @ self.x).transpose(1, 2)


class WaveObserver(nn.Module):
    """Fit phase from the ordered prefix and evolve joint spatial modes to the requested physical times."""

    def __init__(self, ordered=True):
        super().__init__()
        self.ordered = ordered
        self.grid = CoarseGrid()
        channels = self.grid.n_coeff
        width = 128
        modes = 96
        self.register_buffer("temporal", cosine_basis(20, "cpu")[1:7].float())
        self.register_buffer("frequencies", torch.logspace(-2, .24, modes))
        self.geometry = nn.Sequential(nn.Linear(channels+2, 64), nn.LayerNorm(64), nn.SiLU())
        self.state = nn.Sequential(nn.Linear(6*channels+64, width), nn.LayerNorm(width), nn.SiLU(),
                                   nn.Linear(width, 2*modes))
        self.rates = nn.Linear(64, 2*modes)
        nn.init.zeros_(self.rates.weight)
        nn.init.zeros_(self.rates.bias)
        self.spatial = nn.Linear(modes, channels, bias=False)

    def initial(self, prefix):
        mean = prefix.mean(1)
        fluctuations = prefix-mean[:, None]
        scale = fluctuations.square().mean((1, 2), keepdim=True).clamp_min(1.e-5).sqrt()
        speed = mean.square().mean(1, keepdim=True).clamp_min(1.e-5).sqrt()
        cond = self.geometry(torch.cat((mean/speed, speed.log(), scale[:, 0].log()), 1))
        signal = fluctuations / scale
        if not self.ordered:
            # Frame-order control retains every observed value at each spatial coefficient.
            signal = signal.sort(dim=1).values
        a, b = self.state(torch.cat((cond, (self.temporal@signal).flatten(1)), 1)).chunk(2, 1)
        frequency, decay = self.rates(cond).chunk(2, 1)
        frequency = self.frequencies * torch.exp(.9*frequency.tanh())
        decay = .001 + .040 * torch.sigmoid(decay)
        return a, b, frequency, decay, scale

    def advance(self, state, times):
        a, b, frequency, decay, scale = state
        clock = times[:, :, None]
        phases = clock*frequency[:, None]
        waves = (a[:, None]*phases.cos() + b[:, None]*phases.sin()) * (-clock*decay[:, None]).exp()
        output = self.spatial(waves) * scale
        return output-output.mean(1, keepdim=True)


class Coefficients:
    def __init__(self, data, grid):
        self.rows = data.rows
        self.lengths = np.array([data.arrays[r["file"]].shape[1] for r in self.rows])
        self.arrays = torch.zeros(len(self.rows), int(self.lengths.max()), grid.n_coeff, device="cuda")
        for i, row in enumerate(self.rows):
            a = torch.from_numpy(data.arrays[row["file"]])
            for start in range(0, self.lengths[i], 128):
                v = a[:, start:start+128].cuda()
                self.arrays[i, start:start+v.size(1)] = grid.encode(v[None])[0]

    def sample(self, ids, starts, gaps, horizon):
        ids, starts, gaps = [torch.as_tensor(x, device="cuda", dtype=torch.long) for x in (ids, starts, gaps)]
        off = torch.arange(horizon, device="cuda")
        x = self.arrays[ids[:, None], starts[:, None]+torch.arange(20, device="cuda")]
        times = gaps[:, None]+off+1
        y = self.arrays[ids[:, None], starts[:, None]+19+times]
        return x, times.float(), y-y.mean(1, keepdim=True)


def path(seed, ordered):
    return ROOT / "weights" / f"full_residual_wave_observer_{'ordered' if ordered else 'unordered'}_{seed}.pt"


@torch.no_grad()
def fixed_scores(net, bank, ids, role):
    scores = []
    for idx in ids:
        length = bank.lengths[idx]
        origins = np.linspace(0, length-220, 12).astype(int)
        for gap in (0, 10, 30, 70, 170):
            x, times, target = bank.sample(np.repeat(idx, len(origins)), origins, np.full_like(origins, gap), 10)
            pred = net.advance(net.initial(x), times)
            power = target.square().mean((1, 2))
            mse = (pred-target).square().mean((1, 2))
            scores.append(dict(role=role, file=bank.rows[idx]["file"], condition=bank.rows[idx]["re"],
                               gap=gap, count=len(origins), mse=float(mse.mean()), power=float(power.mean())))
    return pd.DataFrame(scores)


def train(bank, seed, ordered, steps):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)
    regimes = sorted({r["re"] for r in bank.rows})
    held = regimes[2::3]
    fit_ids = np.array([i for i,r in enumerate(bank.rows) if r["re"] not in held])
    held_ids = [i for i,r in enumerate(bank.rows) if r["re"] in held]
    counts = pd.Series([bank.rows[i]["re"] for i in fit_ids]).value_counts()
    probabilities = np.array([1/counts[bank.rows[i]["re"]] for i in fit_ids])
    probabilities /= probabilities.sum()
    net = WaveObserver(ordered).cuda()
    optim = torch.optim.AdamW(net.parameters(), lr=.0015)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, steps, eta_min=.0001)
    output = path(seed, ordered)
    resume = output.with_name(output.stem+"_resume.pt")
    config = dict(seed=seed, ordered=ordered, steps=steps, held=held, fit_files=[bank.rows[i]["file"] for i in fit_ids],
                  held_files=[bank.rows[i]["file"] for i in held_ids], code_sha=sha(Path(__file__)),
                  batch=96, latent_modes=96, physical_cells_min_wavelength=8)
    history, curve, best, start = [], [], float("inf"), 0
    if resume.exists():
        ck = torch.load(resume, map_location="cpu")
        assert ck["config"] == config
        net.load_state_dict(ck["model"])
        optim.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        rng.bit_generator.state = ck["numpy_rng"]
        torch.set_rng_state(ck["torch_rng"])
        torch.cuda.set_rng_state_all(ck["cuda_rng"])
        start, best, history, curve = ck["step"], ck["best"], ck["history"], ck["curve"]
    for step in range(start+1, steps+1):
        ids = rng.choice(fit_ids, size=config["batch"], p=probabilities)
        # Include adjacent and distant observations; all target times follow the entire prefix.
        gaps = rng.choice([0, 5, 10, 20, 30, 50, 70, 110, 170], len(ids),
                          p=[.15,.1,.18,.13,.13,.09,.09,.06,.07])
        horizon = 10 if step % 2 else 20
        starts = (rng.random(len(ids))*(bank.lengths[ids]-20-gaps-horizon+1)).astype(int)
        x, times, target = bank.sample(ids, starts, gaps, horizon)
        state = net.initial(x)
        pred = net.advance(state, times)
        loss = ((pred-target)/state[-1]).square().mean()
        optim.zero_grad(set_to_none=True)
        loss.backward()
        norm = float(torch.nn.utils.clip_grad_norm_(net.parameters(), 3))
        if not np.isfinite(norm):
            raise FloatingPointError((step,norm))
        optim.step()
        scheduler.step()
        history.append(dict(step=step, loss=float(loss), gradient=norm))
        if step % 300 == 0 or step == steps:
            table = fixed_scores(net, bank, held_ids, "held")
            by_re = table[table.gap.isin((10,30,70))].groupby(["file","condition"])[["mse","power"]].mean()
            avg = by_re.groupby("condition").mean().mean()
            ratio = float(avg.mse/avg.power)
            curve.append(dict(step=step, relative_mse=ratio))
            if ratio < best:
                best = ratio
                atomic_save(dict(model=net.state_dict(),config=config,step=step), output)
            atomic_save(dict(model=net.state_dict(), config=config, optimizer=optim.state_dict(),
                             scheduler=scheduler.state_dict(), numpy_rng=rng.bit_generator.state,
                             torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all(),
                             step=step, best=best, history=history, curve=curve), resume)
            print(output.stem, step, "held wave skill", round(100*(1-ratio), 2), flush=True)
    ck = torch.load(output, map_location="cuda")
    net.load_state_dict(ck["model"])
    selected = pd.concat([fixed_scores(net, bank, ids, role) for role,ids in
                          (("fit",fit_ids),("held",held_ids))],ignore_index=True)
    tag = output.stem
    selected.to_csv(ROOT/"results"/(tag+"_source.csv"), index=False)
    pd.DataFrame(history).to_csv(ROOT/"results"/(tag+"_training.csv"), index=False)
    pd.DataFrame(curve).to_csv(ROOT/"results"/(tag+"_selection.csv"), index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--arms", nargs="+", choices=("ordered","unordered"), default=["ordered","unordered"])
    args = parser.parse_args()
    configure("cuda")
    bank = Coefficients(Episodes("dipred","fit"), CoarseGrid().cuda())
    for arm in args.arms:
        train(bank, args.seed, arm=="ordered", args.steps)
