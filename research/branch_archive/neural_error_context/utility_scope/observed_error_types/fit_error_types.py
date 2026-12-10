"""Fit observation restoration first, then probe real future physical errors."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from error_type_model import ANCHORS, ARMS, PRETRAINED, ObservationEncoder, ResidualProbe, observation_example
from fit_local import draw_schedule
from history_basis import native_defaults
from kinematics_data import device, digest
from local_data import load_pool, sample_scale
from readout_data import FIT


HERE = Path(__file__).resolve().parent
SCREEN = HERE / "screen"


def fit_draws(frame, seed, steps):
    sampler = draw_schedule(frame, seed, source_balanced=True)
    return np.stack([sampler() for _ in range(steps)])


def tensors(pool, idx):
    return tuple(pool[k][idx] for k in ("x", "h", "combo", "native", "y"))


def intervention(random, n, dev):
    return (torch.tensor(random.integers(0, 3, n), device=dev),
            torch.tensor(random.uniform(.35, .95, n), device=dev, dtype=torch.float32),
            torch.tensor(random.choice([-1., 1.], n), device=dev, dtype=torch.float32),
            (int(random.choice([-8, 8])), int(random.choice([-16, 16]))))


def save(folder, name, state, training, record):
    p = folder / f"{name}.pt"
    torch.save(state, p)
    pd.DataFrame(training).to_csv(folder / f"{name}_training.csv", index=False)
    p.with_suffix(".json").write_text(json.dumps(dict(record, weight=digest(p)), indent=2) + "\n")


def optimizer(model):
    return torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=.0015, weight_decay=.0005)


def update(opt, loss, model):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 3.)
    opt.step()
    return float(gradient)


def origin(frame, draws, info, seed, scale):
    return dict(seed=seed, model=digest(HERE / "error_type_model.py"), code=digest(Path(__file__)),
                draw_hash=hashlib.sha256(draws.tobytes()).hexdigest(), updates=len(draws), fit_windows=len(frame),
                draw_counts=dict(Counter(frame.domain.to_numpy()[draws.ravel()])), scale=scale,
                held_for_selection=False, data=info, new_native_calls=0)


def fit_observer(pool, folder, mode, draws, record):
    seed, scale = record["seed"], record["scale"]
    torch.manual_seed(seed)
    random = np.random.default_rng(seed + 167)
    encoder = ObservationEncoder(scale).cuda()
    opt = optimizer(encoder)
    trace = []
    for step, idx in enumerate(draws):
        x = pool["x"][idx]
        kind, strength, sign, shift = intervention(random, len(idx), x.device)
        context, target, damaged = observation_example(x, kind, strength, sign, mode, shift)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            result, z = encoder(context, damaged)
        mse = (result - target).square().mean()
        loss = mse / scale**2
        if step == 0:
            assert torch.equal(result, damaged)
        gradient = update(opt, loss, encoder)
        trace.append(dict(step=step, physical_mse=float(mse.detach()), loss=float(loss.detach()),
                          input_mse=float((damaged-target).square().mean()), gradient=gradient,
                          correction_energy=float((result.detach()-damaged).square().mean()),
                          latent_power=float(z.detach().float().var(dim=1).mean()),
                          image_gradient=float(encoder.image.weight.grad.norm())))
        if (step + 1) % 150 == 0:
            print("observed", mode, step+1, round(trace[-1]["physical_mse"], 9), flush=True)
    assert max(item["image_gradient"] for item in trace[1:6]) > 0
    save(folder, f"encoder_{mode}", encoder.state_dict(), trace,
         dict(record, arm=mode, trainable=sum(p.numel() for p in encoder.parameters()),
              target="actual_observed_12_velocity_frames"))


def read_encoder(folder, mode):
    path = folder / f"encoder_{mode}.pt"
    receipt = json.loads(path.with_suffix(".json").read_text())
    assert receipt["weight"] == digest(path) and receipt["model"] == digest(HERE / "error_type_model.py")
    encoder = ObservationEncoder(receipt["scale"]).cuda().eval()
    encoder.load_state_dict(torch.load(path, map_location="cpu"))
    return encoder, receipt


def fit_probe(pool, folder, arm, draws, record):
    reference = "aligned" if arm == "displaced_support" else arm
    encoder, saved = read_encoder(folder, reference)
    torch.manual_seed(record["seed"])
    model = ResidualProbe(encoder, arm).cuda()
    opt = optimizer(model)
    trace = []
    for step, idx in enumerate(draws):
        x, h, combo, q, y = tensors(pool, idx)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            forecasts, z = model(x, h, combo, q)
        error = torch.stack([(forecasts[a] - y).square().mean((0, 1, 3, 4)) for a in ANCHORS])
        mse = error.mean()
        loss = mse / model.scale**2
        if step == 0:
            assert torch.equal(forecasts["strong_history"], h) and torch.equal(forecasts["ordinary"], combo)
        gradient = update(opt, loss, model)
        correction = forecasts["ordinary"].detach() - combo
        trace.append(dict(step=step, loss=float(loss.detach()), mse=float(mse.detach()), gradient=gradient,
                          history_mse=float(error[0].detach().mean()), ordinary_mse=float(error[1].detach().mean()),
                          first=float(error[:, 0].detach().mean()), early5=float(error[:, :5].detach().mean()),
                          late5=float(error[:, -5:].detach().mean()), correction_energy=float(correction.square().mean()),
                          alignment_dot=float((correction * (y-combo)).mean()),
                          state_power=float(z.detach().float().var(dim=1).mean()),
                          field_gradient=float(model.fields.weight.grad.norm())))
        if (step + 1) % 150 == 0:
            print("future", arm, step+1, round(trace[-1]["mse"], 9), flush=True)
    assert trace[0]["correction_energy"] == 0 and trace[1]["correction_energy"] > 0
    assert max(item["field_gradient"] for item in trace[1:6]) > 0
    state = {k: v for k, v in model.state_dict().items() if not k.startswith("observer.")}
    save(folder, arm, state, trace, dict(
        record, arm=arm, observer=reference, observer_weight=saved["weight"],
        trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
        total_parameters=sum(p.numel() for p in model.parameters()), target="actual_future_20_velocity_frames",
    ))


def restore(root, seed, arm):
    p = root / str(seed) / f"{arm}.pt"
    receipt = json.loads(p.with_suffix(".json").read_text())
    assert receipt["weight"] == digest(p) and receipt["model"] == digest(HERE / "error_type_model.py")
    observer, obs = read_encoder(p.parent, receipt["observer"])
    assert obs["weight"] == receipt["observer_weight"]
    m = ResidualProbe(observer, arm).cuda().eval()
    missing, extra = m.load_state_dict(torch.load(p, map_location="cpu"), strict=False)
    assert not extra and set(missing) == {"observer." + key for key in observer.state_dict()}
    return m, receipt


def main(a):
    device()
    native_defaults()
    pool, frame, info = load_pool(FIT)
    assert len(frame) == 2199
    scale = float(sample_scale(pool["x"]).median())
    folder = a.output / str(a.seed)
    folder.mkdir(parents=True, exist_ok=True)
    if a.phase in ("all", "observed"):
        draws = fit_draws(frame, a.seed, a.observation_steps)
        record = origin(frame, draws, info, a.seed, scale)
        for mode in PRETRAINED:
            fit_observer(pool, folder, mode, draws, record)
    if a.phase in ("all", "future"):
        draws = fit_draws(frame, a.seed, a.steps)
        record = origin(frame, draws, info, a.seed, scale)
        for arm in ARMS:
            fit_probe(pool, folder, arm, draws, record)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=SCREEN)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--phase", choices=("all", "observed", "future"), default="all")
    p.add_argument("--observation-steps", type=int, default=600)
    p.add_argument("--steps", type=int, default=750)
    main(p.parse_args())
