"""Test out-of-segment identification on physically observed surrogate errors."""

from pathlib import Path

import pandas as pd
import torch
from torch.nn import functional as F

from acquire_poitiers import sha_file, write
from fit_identified_transition import tile
from local_context_operator import SCALE
from probe_repeatability import PANEL_NAMES, load_panels
from score_external import GZIP


ROOT = Path(__file__).resolve().parent
ARMS = ("zero", "persistence", "local", "neighbors", "global")
RIDGE = .12


def share(value, arm):
    if arm == "local":
        return value
    if arm == "global":
        return value.mean((1, 2), keepdim=True).expand_as(value)
    if arm == "neighbors":
        b, h, w, m, n = value.shape
        q = value.reshape(b, h, w, m * n).permute(0, 3, 1, 2)
        q = F.avg_pool2d(q, 3, stride=1, padding=1, count_include_pad=False)
        return q.permute(0, 2, 3, 1).reshape(b, h, w, m, n)
    raise ValueError(arm)


def identify(previous, driver, later, arm, penalty=RIDGE):
    """Pool sufficient statistics before the ridge solve, leaving state sites intact."""
    p = previous.shape[-1]
    x = torch.cat((previous, driver), -1)
    xt = x.transpose(-1, -2)
    gram = share(xt @ x / x.shape[-2], arm)
    cross = share(xt @ later / x.shape[-2], arm)
    eye = torch.eye(x.shape[-1], device=x.device, dtype=x.dtype)
    matrix = torch.linalg.solve(gram + penalty * eye, cross)
    state, inputs = matrix.split((p, driver.shape[-1]), dim=-2)
    return state, inputs


@torch.no_grad()
def forecasts(error, incoming, held, arm):
    target = error[..., held, 1:, :]
    recent = error[..., held, :-1, :]
    if arm == "zero":
        return torch.zeros_like(target), torch.zeros_like(target), None
    if arm == "persistence":
        return recent, recent[..., :1, :].expand_as(target), None
    chosen = [i for i in range(3) if i != held]
    e = error[..., chosen, :, :]
    f = incoming[..., chosen, :, :]
    a, b = identify(e[..., :-1, :].flatten(3, 4), f[..., :-1, :].flatten(3, 4),
                    e[..., 1:, :].flatten(3, 4), arm)
    forcing = incoming[..., held, :-1, :] @ b
    reset = recent @ a + forcing
    steps = []
    state = recent[..., :1, :]
    for contribution in forcing.split(1, dim=3):
        state = state @ a + contribution
        steps.append(state)
    return reset, torch.cat(steps, dim=3), a


@torch.no_grad()
def run():
    panels, encoded, identity = load_panels()
    outcomes, stability = [], []
    for scope, panel, inputs in zip(PANEL_NAMES, panels, encoded):
        obs, e, _, _ = inputs["features"]
        errors = tile(e).unflatten(3, (3, 4))
        drivers = tile(obs).unflatten(3, (3, 4))
        for arm in ARMS:
            matrices = []
            for held in range(3):
                teacher, free, matrix = forecasts(errors, drivers, held, arm)
                if matrix is not None:
                    matrices.append(matrix)
                target = errors[..., held, 1:, :]
                for mode, forecast in (("one_step", teacher), ("rollout", free)):
                    physical_mse = (SCALE * (forecast - target)).square().mean((1, 2, 4))
                    assert physical_mse.isfinite().all() and physical_mse.shape == (len(errors), 3)
                    for i, loss in enumerate(physical_mse.moveaxis(-1, 0)):
                        outcomes.append(panel["rows"][["file", "group", "rate", "boundary"]].assign(
                            scope=scope, arm=arm, mode=mode, lead=i + 1, cut=8 + 4 * held, mse=loss.cpu().numpy()
                        ))
            if matrices:
                estimates = torch.stack(matrices, dim=1)
                spread = estimates.var(dim=1, unbiased=False).mean((1, 2, 3, 4))
                norm = estimates.square().mean((1, 2, 3, 4, 5))
                stability.append(panel["rows"][["file", "group", "rate", "boundary"]].assign(
                    scope=scope, arm=arm, split_variance=spread.cpu().numpy(), map_mean_square=norm.cpu().numpy()
                ))
    scores = pd.concat(outcomes, ignore_index=True)
    key = ["scope", "file", "rate", "boundary", "arm", "mode", "lead", "cut"]
    assert not scores.duplicated(key).any() and set(scores.lead) == {1, 2, 3}
    scores.to_csv(ROOT / "observed_only.csv.gz", index=False, compression=GZIP)
    pd.concat(stability, ignore_index=True).to_csv(ROOT / "observed_map_stability.csv", index=False)
    print(scores.groupby(["scope", "arm", "mode", "file"]).mse.mean()
          .groupby(level=[0, 1, 2]).mean().unstack("mode").to_string(), flush=True)
    write(ROOT / "probe_receipt.json", dict(code=sha_file(__file__), protocol=sha_file(ROOT / "PROTOCOL.md"),
          cache=identity, original_windows=int(len(scores) / (len(ARMS) * 18)), new_confirmation_opened=0,
          actual_future_values_used_by_probe=0, new_native_denoises=0, inner_segments=[8, 12, 16],
          products={name: sha_file(ROOT / name) for name in ("observed_only.csv.gz", "observed_map_stability.csv")}))


if __name__ == "__main__":
    run()
