"""Run a frozen patch readout on one 20-frame DiPred forecast."""
import argparse
from pathlib import Path

import numpy as np
import torch

from flow import CHECKPOINT, Native, sha
from .data import ROOT
from .local_pulse_credit import Trajectory
from .reflected_residual_training import Reference
from .single_window_residual import FRAMES
from .single_window_ridge_state import MODES, TAG, PatchRidge

ARMS = (*MODES, "ordered_eight", "lead_ordered", "split_ordered", "frame_spatial", "flow_current", "linear_decoder")


def load_probe(arm):
    if arm == "lead_ordered":
        from .single_window_lead_state import load_lead

        return load_lead(arm)
    if arm == "split_ordered":
        from .single_window_split_state import load_split

        return load_split(arm)
    if arm == "frame_spatial":
        from .single_window_transport_tangent import TAG as TANGENT
        from .single_window_transport_transfer import load_model

        return load_model(arm, 0, TANGENT)
    if arm == "flow_current":
        from .single_window_condition_transport import load_condition

        return load_condition(arm)
    path = ROOT / "weights" / f"{TAG}_{arm}.pt"
    saved = torch.load(path, map_location="cuda")
    assert saved["backbone"] == sha(CHECKPOINT)
    return PatchRidge(saved["center"], saved["standard"], saved["weight"], saved["bias"], saved["mode"])


@torch.inference_mode()
def forecast(observed, arm="ordered"):
    single = observed.ndim == 4
    batch = observed[None] if single else observed
    if batch.ndim != 5 or not len(batch) or batch.shape[1:] != (2, FRAMES, 32, 64):
        raise ValueError("Expected [2,20,32,64] or [N,2,20,32,64] measured velocities")
    native = Native()
    prefix = torch.as_tensor(batch, device="cuda", dtype=torch.float32).contiguous()
    if arm == "linear_decoder":
        from .single_window_stage_linear_release import LinearStageRelease

        result = LinearStageRelease().forecast(native, prefix).cpu().numpy()
    else:
        correction = load_probe(arm)
        with Trajectory(native) as trace:
            raw, _ = trace.issue(Reference(None), None, prefix, 0)
        assert trace.calls == len(prefix)*4
        result = (raw + correction.correction(native, prefix, raw)).cpu().numpy()
    return result[0] if single else result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--arm", choices=ARMS, default="ordered")
    args = parser.parse_args()
    result = forecast(np.load(args.prefix, allow_pickle=False), args.arm)
    with args.output.open("wb") as handle:
        np.save(handle, result, allow_pickle=False)
