"""Run one frozen DiPred issue and one residual exchange correction on a physical array."""

from fit_exchange import ARMS, ROOT, STEPS

import argparse
from pathlib import Path

import numpy as np
import torch

from acquire_poitiers import sha_file
from exchange_state import ExchangeState
from fit_horizon_state import verify
from frozen_blend import weights
from issue_driven import DrivenIssuer
from issue_prospective_band import TIMES
from issue_support_state import StateIssuer
from train_prefix import configure


class ExchangeIssuer(DrivenIssuer):
    def __init__(self, fold, medium, arm, step):
        # The inherited field handler uses the same condition packet for both state modules.
        StateIssuer.__init__(self, fold, "signed_state", 240, None, None, medium == "piv")
        run = ROOT / "fits"
        folder = run / str(fold) / arm
        path = folder / f"step{step}.pt"
        assert verify(run)["fits"][f"{fold}/{arm}"] == sha_file(folder / "receipt.json")
        assert sha_file(path) == verify(folder)["products"][path.name]
        self.state = ExchangeState().cuda().eval()
        self.state.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        self.arm, self.medium = arm, medium
        self.coefficients = weights()
        self.forecast_weights["exchange"] = sha_file(path)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--medium", choices=("piv", "cfd"), required=True)
    cli.add_argument("--rate", type=int, choices=(1, 2), required=True)
    cli.add_argument("--fold", type=int, choices=(0, 1, 2), default=0)
    cli.add_argument("--arm", choices=ARMS, default=ARMS[0])
    cli.add_argument("--step", type=int, choices=STEPS, default=STEPS[-1])
    args = cli.parse_args()
    values = np.load(args.input, allow_pickle=False)
    if values.shape != (2, 20, 32, 64) or not np.isfinite(values).all() or args.output.exists():
        cli.error("Supply a finite physical 20-frame velocity array and an unused output path.")
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    x = torch.as_tensor(values, device="cuda", dtype=torch.float32).unsqueeze(0)
    model = ExchangeIssuer(args.fold, args.medium, args.arm, args.step)
    y = model.correct(x, args.rate, *model.single_issue(x, args.rate))
    engine = model.engine.spatial.engine
    assert engine.steps == TIMES and engine.reference.denoises == 4
    assert y.shape == x.shape and y.isfinite().all()
    with args.output.open("xb") as handle:
        np.save(handle, y[0].numpy(), allow_pickle=False)
    print("Issued 20 physical velocity frames with four Native denoises.")


if __name__ == "__main__":
    main()
