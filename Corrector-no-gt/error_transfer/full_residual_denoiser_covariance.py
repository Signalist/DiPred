"""Test exact projected derivatives of the original denoiser for cross-frame, cross-scale residual prediction."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from flow import CHECKPOINT, sha
from .data import CACHE, Episodes, ROOT, groups
from .full_residual_frequency_interactions import Triads
from .full_residual_matched_age import predict_without_source_donors
from .full_residual_smoother_data import filename as source_cache, pool
from .full_residual_train import atomic_save
from .single_forecast import Forecast
from .stacked_transport import IssuedDraw
from wake_audit.evaluate import configure


# Integer Fourier coordinates in (row, column) of the 16 x 32 pooled crop.
# Each carrier has distinct orientation or scale and lies strictly inside the fine band.
WAVES = ((0, 7), (2, 6), (-2, 6), (4, 3), (-3, 8), (1, 11))
WINDOWS = (2, 5, 9)
BLOCKS = 4
TAG = "full_residual_denoiser_covariance"


class Projections:
    def __init__(self, std):
        self.grid = Triads(std.device)
        ny, nx = self.grid.shape
        coords = torch.tensor(WAVES, device=std.device)
        self.q = (coords[:, 0] % ny) * nx + coords[:, 1]
        k = self.grid.low
        self.a = ((k[:, None] // nx + coords[:, 0]) % ny) * nx + (k[:, None] % nx + coords[:, 1]) % nx
        self.valid = self.grid.high.flatten()[self.a]
        assert self.grid.high.flatten()[self.q].all()
        self.std = std
        with torch.enable_grad():
            x = torch.zeros(1, 2, 20, 32, 64, device=std.device, requires_grad=True)
            anchors = self.anchors(self.physical(x))
            self.probes = [torch.autograd.grad(v, x, retain_graph=True)[0].contiguous()
                           for v in torch.view_as_real(anchors).flatten()]

    def physical(self, normalized):
        return self.grid.high_rot(pool(normalized * self.std))

    def anchors(self, h):
        return h[:, :, self.q].unflatten(1, (BLOCKS, 5)).mean(2)

    def product(self, h):
        left = h[:, :, self.a] * self.valid
        right = self.anchors(h).transpose(1, 2)
        return left[..., None] * right[:, None, None].conj()

    @torch.inference_mode(False)
    @torch.enable_grad()
    def derivative(self, clean, noisy, factor):
        # One original clean forward, two exact real VJPs per complex carrier and anchor block.
        # The covariance identity for an exact Gaussian denoising mean gives factor * J.
        # The trained network can also have a skew part, measured on the anchor subspace.
        columns, audit_rows = [], []
        for idx, grad in enumerate(self.probes):
            v = torch.autograd.grad(clean, noisy, grad.expand_as(clean),
                                    retain_graph=idx + 1 < len(self.probes))[0]
            h = self.physical(v) * factor
            audit_rows.append(torch.view_as_real(self.anchors(h)).reshape(len(h), -1))
            projected = h[:, :, self.a[:, (idx // 2) % len(self.q)]] * self.valid[:, (idx // 2) % len(self.q)]
            if idx % 2 == 0:
                real = projected
            else:
                columns.append(real - 1j * projected)
        field = torch.stack(columns, -1).unflatten(-1, (BLOCKS, len(self.q))).transpose(-1, -2)
        matrix = torch.stack(audit_rows, 1)
        return field.detach(), matrix.detach()


class ObservedDenoiser(nn.Module):
    def __init__(self, net, step):
        super().__init__()
        self.net = net
        self.step = step
        self.window = 1
        self.trace = None
        self.labels = []

    def forward(self, x, labels, h):
        label = int(labels[0])
        self.labels.append(label)
        if self.window in WINDOWS and label == self.step:
            with torch.inference_mode(False), torch.enable_grad():
                noisy = x.detach().clone().requires_grad_()
                clean = self.net(noisy, labels.clone(), h.detach().clone())
                self.trace = noisy, clean
            return clean.detach()
        return self.net(x, labels, h)


def rank_one_check(proj):
    generator = torch.Generator(device=proj.std.device).manual_seed(139)
    direction = torch.randn(1, 2, 20, 32, 64, device=proj.std.device, generator=generator)
    direction /= direction.norm()
    x = torch.zeros_like(direction, requires_grad=True)
    clean = (x * direction).sum() * direction
    estimated, matrix = proj.derivative(clean, x, 1.)
    exact = proj.product(proj.physical(direction))
    rel = float((estimated - exact).norm() / exact.norm())
    skew = float((matrix - matrix.mT).norm() / matrix.norm())
    assert rel < 2e-5 and skew < 2e-5
    return dict(rank_one_relative_error=rel, rank_one_relative_skew=skew)


def cache_path(seed, step):
    return CACHE / f"{TAG}_step{step}_s{seed}.pt"


def collect(seed, step):
    device = "cuda"
    model = Forecast()
    native = model.gain.path.native.native
    draw = IssuedDraw(native)
    model.gain.path.native = draw
    proj = Projections(native.std)
    checks = rank_one_check(proj)
    original = native.net.net
    observer = ObservedDenoiser(original, step)
    native.net.net = observer
    data = Episodes("dipred", "fit")
    prior = torch.load(source_cache(seed), map_location="cpu")
    cases = data.cases(200, "fit", seed)
    assert [(r["file"], r["start"]) for r in cases] == [(r["file"], r["origin"]) for r in prior["rows"]]
    abar = float(native.net.abar[step // 33])
    factor = (1 - abar) / abar ** .5
    config = dict(step=step, seed=seed, abar=abar, factor=factor, windows=WINDOWS, waves=WAVES,
                  source_code=sha(Path(__file__)), native_sha=sha(CHECKPOINT), source_cache_code=prior["code"])
    rows, buffers, times = [], {}, []
    max_change = 0.
    max_change_rms_ratio = 0.
    paired_native_change = None
    schedule_calls = 0
    started = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    original_calls = []
    handle = original.register_forward_pre_hook(lambda net, args: original_calls.append(int(args[1][0])))
    try:
        for n, batch in enumerate(groups(cases, 4)):
            seq = data.load(batch, 200)
            init = seq[:, :, :20].contiguous()
            mu = pool(init).mean(2, keepdim=True)
            initial_fine = proj.grid.high_rot(pool(init) - mu)
            scale = initial_fine[:, :, proj.grid.q].abs().square().mean((1, 2)).sqrt().clamp_min(.001)
            observer.window = 1
            observer.labels.clear()
            original_calls.clear()
            offset = 4 * n

            def observe(t, h, p):
                nonlocal max_change, max_change_rms_ratio, paired_native_change
                j = t // 20 + 1
                assert observer.window == j
                observer.window += 1
                if j not in WINDOWS:
                    return
                noisy, clean = observer.trace
                observer.trace = None
                delta = pool(p).cpu() - prior["issued"][offset:offset+len(batch), j]
                max_change = max(max_change, float(delta.abs().max()))
                ref_mse = prior["mse"][offset:offset+len(batch), j-1]
                ratio = (delta.double().square().mean((1,2,3,4)) / ref_mse.clamp_min(1e-15)).sqrt()
                max_change_rms_ratio = max(max_change_rms_ratio, float(ratio.max()))
                assert max_change_rms_ratio < .002, max_change_rms_ratio
                if paired_native_change is None:
                    # Separate audit on the identical input, excluded from the experimental draw count.
                    native.net.net = original
                    try:
                        ref = native(h)
                    finally:
                        native.net.net = observer
                    assert original_calls[-4:] == [99,66,33,0]
                    del original_calls[-4:]
                    paired_native_change = float((ref-draw.field).abs().max())
                    assert paired_native_change < 2e-6
                y = seq[:, :, 20*j:20*(j+1)]
                measured, issued, raw = [pool(v) for v in (y, p, draw.field)]
                stage = pool(clean.detach() * native.std + native.mean)
                torch.cuda.synchronize()
                begin = perf_counter()
                covariance, matrix = proj.derivative(clean, noisy, factor)
                torch.cuda.synchronize()
                times.append((perf_counter() - begin) / len(batch))
                features = {name: proj.product(proj.grid.high_rot(v - mu)) / scale[:, None, None, None, None]
                            for name, v in (("native", raw), ("clean", stage), ("measured", measured))}
                low = [proj.grid.small(v) for v in (issued, raw, pool(h))]
                features.update(covariance=covariance / scale[:, None, None, None, None], matrix=matrix,
                                low=torch.cat((low[0], low[1], low[2]), -1), target=proj.grid.small(measured-issued),
                                mse=(p-y).double().square().mean((1, 2, 3, 4)))
                for key, value in features.items():
                    buffers.setdefault(key, []).append(value.detach().cpu())
                rows.extend(dict(file=r["file"], origin=r["start"], condition=r["re"], window=j) for r in batch)

            predict_without_source_donors(model, init, 10, batch, observe)
            assert original_calls == observer.labels == [99, 66, 33, 0] * 10
            schedule_calls += len(original_calls) * len(batch)
            if n == 0 or (n+1) % 10 == 0:
                print("source", seed, n+1, "/", len(cases)//4, "file batches", flush=True)
    finally:
        handle.remove()
        native.net.net = original
    checks.update(seconds=perf_counter()-started, max_issued_pooled_change=max_change, cases=len(cases),
                  max_issued_rms_vs_strong_rmse=max_change_rms_ratio, identical_history_native_max_change=paired_native_change,
                  separate_reference_audit_calls=4*len(cases[:4]), native_calls=schedule_calls, vjps_per_inspected_draw=len(proj.probes),
                  median_vjp_analysis_ms_per_case_in_batch4=1000*float(np.median(times)),
                  peak_collection_mib=torch.cuda.max_memory_allocated()/2**20)
    package = dict(config=config, checks=checks, rows=rows, **{k:torch.cat(v) for k,v in buffers.items()})
    atomic_save(package, cache_path(seed, step))
    return package


def timed_features(f):
    # f[b, physical_time, coarse_spatial_mode, fine_carrier, reference_time_block].
    block = torch.arange(20, device=f.device) // 5
    def at(t):
        return f.gather(-1, t[None, :, None, None, None].expand(*f.shape[:-1], 1))[..., 0]
    same, past, future = at(block), at((block-1).clamp_min(0)), at((block+1).clamp_max(3))
    return torch.cat((same, (past+future)*.5, (future-past)*.5), -1)


def regression(x, y, train, weight):
    # Each low spatial frequency has its own complex two-velocity readout.
    a = x[train].permute(2, 0, 1, 3)
    b = y[train].permute(2, 0, 1, 3)
    weighted = (a * weight[None, :, None, None]).flatten(1, 2)
    gram = weighted.mH @ a.flatten(1, 2)
    cross = weighted.mH @ b.flatten(1, 2)
    diagonal = gram.diagonal(dim1=1, dim2=2).real
    penalty = .06 * (diagonal + .001 * diagonal.mean(-1, keepdim=True)).clamp_min(1e-22)
    return torch.linalg.solve(gram + torch.diag_embed(penalty), cross)


def unit_center(x):
    return x - x.mean(1, keepdim=True)


def test(package):
    df = pd.DataFrame(package["rows"])
    data = {k:v.cuda() for k,v in package.items() if torch.is_tensor(v)}
    held_re = sorted(df.condition.unique())[2::3]
    train = torch.tensor(~df.condition.isin(held_re).values, device="cuda")
    source = df.loc[train.cpu().numpy()].copy()
    weight = 1 / (source.groupby("condition").file.transform("nunique") * source.groupby("file").origin.transform("size"))
    weight = torch.tensor(weight.values, device="cuda")
    # Swap entire joint responses between different origins in the same file and window.
    swap = np.empty(len(df), dtype=int)
    for _, part in df.groupby(["file", "window"]):
        ids = part.sort_values("origin").index.values
        assert len(ids)==4 and part.origin.nunique()==4
        swap[ids] = np.roll(ids, 2)
    c = data["covariance"]
    fixed = c.mean(-1, keepdim=True).expand_as(c)
    feat = {key:timed_features(data[key]) for key in ("native", "clean", "measured")}
    feat.update(cov=timed_features(c), other=timed_features(c[swap]), static=timed_features(fixed),
                wrong=timed_features(c.roll(1, 2)), reversed=timed_features(c.flip((-1,))))
    arms = dict(base=(), native=("native",), clean=("native","clean"), cov=("native","cov"),
                full=("native","clean","cov"), static=("native","clean","static"),
                wrong=("native","clean","wrong"), other=("native","clean","other"),
                reversed=("native","clean","reversed"), measured=("native","clean","measured"))
    rows, weights = [], {}
    denominator = data["mse"]
    for arm, names in arms.items():
        x = torch.cat([data["low"]] + [feat[name] for name in names], -1)
        for kind, func in (("wave", unit_center), ("mean", lambda v:v.mean(1, keepdim=True))):
            xx, y = func(x), func(data["target"])
            w = regression(xx, y, train, weight)
            delta = torch.einsum("btkf,kfc->btkc", xx, w)
            gain = (2*(delta.conj()*y).real - delta.abs().square()).sum((2, 3)).mean(1)/512
            power = delta.abs().square().sum((2, 3)).mean(1)/512
            rows.append(df.assign(arm=arm, component=kind, role=np.where(train.cpu().numpy(), "fit", "held"),
                                  gain=gain.cpu().numpy(), power=power.cpu().numpy(), mse=denominator.cpu().numpy()))
            weights[arm, kind] = w.cpu()
    d = pd.concat(rows, ignore_index=True)
    stats = df.copy()
    m = data["matrix"]
    sym = .5*(m+m.mT)
    eig = torch.linalg.eigvalsh(sym)
    stats["skew_fraction"] = ((m-sym).norm(dim=(1,2))/m.norm(dim=(1,2)).clamp_min(1e-20)).cpu().numpy()
    stats["negative_spectral_power_fraction"] = (eig.clamp_max(0).square().sum(1)/eig.square().sum(1).clamp_min(1e-30)).cpu().numpy()
    stats["context_change_fraction"] = ((m-m[swap]).norm(dim=(1,2))/m.norm(dim=(1,2)).clamp_min(1e-20)).cpu().numpy()
    stats["role"] = np.where(train.cpu().numpy(), "fit", "held")
    out = []
    keys = ["role","arm","component"]
    values = ["gain","power","mse"]
    for span, part in [("W2,5,9",d)] + [(f"W{j}", d[d.window==j]) for j in WINDOWS]:
        re = part.groupby(keys+["condition","file"])[values].mean().groupby(keys+["condition"]).mean()
        eq = re.groupby(keys).mean().assign(condition="equal_Re").set_index("condition", append=True)
        s = pd.concat([re,eq]).reset_index()
        out.append(s.assign(period=span, gain_pct=100*s.gain/s.mse))
    return d, pd.concat(out, ignore_index=True), stats, weights


def main(step, seeds):
    CACHE.mkdir(exist_ok=True, parents=True)
    for seed in seeds:
        path = cache_path(seed, step)
        p = torch.load(path, map_location="cpu") if path.exists() else collect(seed, step)
        assert p["config"]["source_code"] == sha(Path(__file__)) and p["config"]["native_sha"] == sha(CHECKPOINT)
        d, summary, stats, weights = test(p)
        tag = f"{TAG}_step{step}_s{seed}"
        result = ROOT/"results"
        d.to_csv(result/(tag+"_records.csv.gz"), index=False)
        summary.to_csv(result/(tag+"_summary.csv"), index=False)
        stats.to_csv(result/(tag+"_jacobian.csv"), index=False)
        atomic_save(dict(config=p["config"], weights=weights), ROOT/"weights"/(tag+".pt"))
        (result/(tag+"_audit.json")).write_text(json.dumps(dict(config=p["config"], checks=p["checks"]),indent=2)+"\n")
        print(summary.query('role=="held" and condition=="equal_Re" and component=="wave"').pivot(
              index="arm",columns="period",values="gain_pct").round(3).to_string(), flush=True)
        print(stats.groupby("role")[["skew_fraction","negative_spectral_power_fraction","context_change_fraction"]].mean(),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", type=int, choices=[0,33,66], default=33)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42,7])
    args = parser.parse_args()
    configure("cuda")
    main(args.step, args.seeds)
