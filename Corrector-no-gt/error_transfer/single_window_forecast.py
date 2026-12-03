"""Produce exactly one 20-frame correction from 20 measured frames."""
import argparse
from pathlib import Path

import numpy as np
import torch

from flow import Native
from .local_pulse_credit import Trajectory
from .single_window_residual import ARMS, FRAMES, load_one


@torch.inference_mode()
def forecast(prefix, arm, seed):
    single = prefix.ndim == 4
    batch = prefix[None] if single else prefix
    if batch.ndim != 5 or not len(batch) or batch.shape[1:] != (2, FRAMES, 32, 64):
        raise ValueError("Expected [2,20,32,64] or [N,2,20,32,64] measured velocities")
    native = Native()
    model = load_one(arm, seed)
    observed = torch.as_tensor(batch, device="cuda", dtype=torch.float32).contiguous()
    with Trajectory(native) as trace:
        predicted, _ = trace.issue(model, model.prepare(observed), observed, 0)
    assert trace.calls == len(observed)*4 and predicted.shape == observed.shape
    result = predicted.cpu().numpy()
    return result[0] if single else result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--arm", choices=ARMS, default="spatial")
    parser.add_argument("--seed", type=int, choices=(42, 7), default=42)
    args = parser.parse_args()
    result = forecast(np.load(args.prefix, allow_pickle=False), args.arm, args.seed)
    with args.output.open("wb") as handle:
        np.save(handle, result, allow_pickle=False)
