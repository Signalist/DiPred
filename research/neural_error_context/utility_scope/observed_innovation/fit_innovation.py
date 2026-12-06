"""Fit matched innovation models to real observation and twenty-frame forecast targets."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import pandas as pd
import torch

from fit_local import draw_schedule
from history_basis import native_defaults
from innovation_model import ANCHORS, MODES, InnovationForecast
from kinematics_data import device, digest
from local_data import load_pool, sample_scale
from readout_data import FIT


HERE = Path(__file__).resolve().parent
SCREEN = HERE / "screen"
AUXILIARY = .15
INITIAL_MODEL_SHA = "80925c0c6a5fc428344aa23a449afcc63c3077ee67ba58aeef0065aab7fdb438"


def take(data, select):
    return tuple(data[k][select] for k in ("x", "h", "combo", "native", "y"))


def run_arm(pool, frame, receipt, mode, seed, budget, root, scale, persistent):
    torch.manual_seed(seed)
    model = InnovationForecast(mode, scale, persistent=persistent).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.0005)
    draws = draw_schedule(frame, seed, source_balanced=True)
    key = hashlib.sha256()
    tally = Counter()
    domain = frame.domain.to_numpy()
    log = []
    for k in range(budget):
        ix = draws()
        tally.update(domain[ix])
        key.update(ix.tobytes())
        x, h, combo, q, y = take(pool, ix)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            future, observed, state, final_state = model(x, h, combo, q)
        future_error = torch.stack([(future[label] - y).square().mean((0, 1, 3, 4)) for label in ANCHORS])
        obs_mse = (observed - x[:, :, 1:]).square().mean()
        loss = (future_error.mean() + AUXILIARY * obs_mse) / scale**2
        if k == 0:
            assert torch.equal(observed, x[:, :, :-1])
            assert torch.equal(future["ordinary"], combo) and torch.equal(future["strong_history"], h)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        g = torch.nn.utils.clip_grad_norm_(model.parameters(), 3.)
        opt.step()
        with torch.no_grad():
            past_error = (x.diff(dim=2)).square().mean()
            extra = (future["ordinary"] - combo).square().mean()
            log.append(dict(
                step=k, loss=float(loss), observed_mse=float(obs_mse), observed_persistence=float(past_error),
                future_mse=float(future_error.mean()), future_history_mse=float(future_error[0].mean()),
                future_ordinary_mse=float(future_error[1].mean()), first=float(future_error[:, 0].mean()),
                early5=float(future_error[:, :5].mean()), late5=float(future_error[:, -5:].mean()),
                gradient=float(g), correction_energy=float(extra), observed_state_power=float(state.square().mean()),
                forecast_state_power=float(final_state.square().mean()),
                observed_prediction_gradient=float(model.one_step[-1].weight.grad.norm()),
                shared_transition_gradient=float(model.transition.weight.grad.norm()),
            ))
        if (k + 1) % 150 == 0:
            print(mode, seed, k + 1, round(log[-1]["future_mse"], 8), round(log[-1]["observed_mse"], 8), flush=True)
    assert all(r["loss"] == r["loss"] for r in log)
    assert log[0]["correction_energy"] == 0 and log[1]["correction_energy"] > 0
    assert max(r["shared_transition_gradient"] for r in log[1:6]) > 0
    folder = root / str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / f"{mode}.pt"
    torch.save(model.state_dict(), dest)
    pd.DataFrame(log).to_csv(folder / f"{mode}_training.csv", index=False)
    dest.with_suffix(".json").write_text(json.dumps(dict(
        code=digest(Path(__file__)), model=digest(HERE / "innovation_model.py"), weight=digest(dest),
        mode=mode, seed=seed, windows=len(frame), updates=budget, trainable=sum(p.numel() for p in model.parameters()),
        draw_hash=key.hexdigest(), draw_count=dict(tally), velocity_scale=scale,
        auxiliary_weight=AUXILIARY, persistent_observation=persistent,
        valid_used_for_selection=False, new_native_calls=0, data=receipt,
    ), indent=2) + "\n")


def restore(root, seed, mode):
    p = root / str(seed) / f"{mode}.pt"
    saved = json.loads(p.with_suffix(".json").read_text())
    assert saved["weight"] == digest(p) and saved["mode"] == mode
    persistent = saved.get("persistent_observation", False)
    expected = digest(HERE / "innovation_model.py")
    allowed = (expected,) if persistent else (expected, INITIAL_MODEL_SHA)
    assert saved["model"] in allowed
    net = InnovationForecast(mode, saved["velocity_scale"], persistent=persistent).cuda().eval()
    net.load_state_dict(torch.load(p, map_location="cpu"))
    return net, saved


def main(a):
    device()
    native_defaults()
    pool, frame, receipt = load_pool(FIT)
    assert len(frame) == 2199
    pool.pop("error")
    scale = float(sample_scale(pool["x"]).median())
    assert scale > 1e-5
    for m in a.arms:
        for seed in a.seeds:
            run_arm(pool, frame, receipt, m, seed, a.steps, a.output, scale, a.persistent_observation)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=SCREEN)
    p.add_argument("--arms", nargs="+", choices=MODES, default=MODES)
    p.add_argument("--seeds", nargs="+", type=int, default=(42,))
    p.add_argument("--steps", type=int, default=900)
    p.add_argument("--persistent-observation", action="store_true")
    main(p.parse_args())
