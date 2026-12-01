"""Run the frozen forced-cylinder corrector on an observed velocity prefix in physical units."""
import argparse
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
    args = parser.parse_args()

    data = np.load(args.prefix, allow_pickle=False)
    if data.ndim != 5 or data.shape[0] < 1 or data.shape[1:] != (2, 20, 32, 64):
        parser.error("expected [batch, 2, 20, 32, 64] with at least one prefix")
    if not 20 <= args.horizon <= 1200 or args.horizon % 20:
        parser.error("horizon must be a multiple of 20 between 20 and 1200")
    if not np.issubdtype(data.dtype, np.floating) or not np.isfinite(data).all():
        parser.error("the prefix must contain finite floating-point velocities")
    if args.output.resolve() == args.prefix.resolve():
        parser.error("choose an output path distinct from the prefix")

    configure("cuda")
    history = torch.as_tensor(data, dtype=torch.float32, device="cuda").contiguous()
    model = Forecast("forced", "modal_ordered_oof", seed=42, backbone=42)
    result = model(history, args.horizon)
    if not torch.isfinite(result).all():
        raise FloatingPointError("nonfinite prediction")
    with args.output.open("wb") as out:
        np.save(out, result.cpu().numpy(), allow_pickle=False)


if __name__ == "__main__":
    main()
