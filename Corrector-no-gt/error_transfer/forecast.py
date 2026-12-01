"""Run a frozen flow corrector on an observed velocity prefix in physical units."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from wake_audit.evaluate import configure
from .compare_paths import Forecast


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix", type=Path, help="NumPy array with shape [batch, 2, 20, 32, 64]")
    parser.add_argument("output", type=Path, help="Path for the predicted velocity array")
    parser.add_argument("--horizon", type=int, default=200)
    parser.add_argument("--domain", choices=["forced","airfoil"], default="forced")
    parser.add_argument("--operator", choices=["dipred","foil_fno"], default="dipred",
                        help="backbone for the airfoil deployment")
    args = parser.parse_args()

    data = np.load(args.prefix, allow_pickle=False)
    if data.ndim != 5 or data.shape[0] < 1 or data.shape[1:] != (2, 20, 32, 64):
        parser.error("expected [batch, 2, 20, 32, 64] with at least one prefix")
    maximum = 1200 if args.domain == "forced" else 960
    if not 20 <= args.horizon <= maximum or args.horizon % 20:
        parser.error(f"horizon must be a multiple of 20 between 20 and {maximum}")
    if not np.issubdtype(data.dtype, np.floating) or not np.isfinite(data).all():
        parser.error("the prefix must contain finite floating-point velocities")
    if args.output.resolve() == args.prefix.resolve():
        parser.error("choose an output path distinct from the prefix")

    configure("cuda")
    history = torch.as_tensor(data, dtype=torch.float32, device="cuda").contiguous()
    if args.domain == "forced":
        model = Forecast("forced", "modal_ordered_oof", seed=42, backbone=42)
        result = model(history, args.horizon)
    else:
        from .data import ROOT
        from .posterior_rollout import Airfoil, FieldPath, FourierBase, inputs, checkpoint
        receipt = json.loads((ROOT/"results/freeze_airfoil_posterior.json").read_text())
        primary = receipt["primary"]
        base = FieldPath("dipred") if args.operator == "dipred" else FourierBase(42)
        model = Airfoil(base, inputs(), primary)
        weight = torch.load(checkpoint(primary, 42), map_location="cuda")["w"]
        result = model.forecast(history, args.horizon, weight)
    if not torch.isfinite(result).all():
        raise FloatingPointError("nonfinite prediction")
    with args.output.open("wb") as out:
        np.save(out, result.cpu().numpy(), allow_pickle=False)


if __name__ == "__main__":
    main()
