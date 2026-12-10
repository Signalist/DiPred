"""Issue one legal window with the learned spatial state using a single DiPred trajectory."""

import argparse
from pathlib import Path

import numpy as np
import torch

from acquire_poitiers import sha_file
from fit_dictionary import ROOT, packet
from fit_recurrent_rotation import SHELF, restore
from issue_conditioned import ContextIssuer
from issue_forecast_stress import audit
from recurrent_rotation import MODES, rollout
from run_innovations import read_json
from train_prefix import configure


class StateIssuer(ContextIssuer):
    def __init__(self, fold, seed, mode, step):
        super().__init__(fold, ("expert_aligned",))
        path = SHELF / str(seed)
        loc = path / str(fold) / mode
        receipt = read_json(path / "receipt.json")
        assert receipt["fits"][f"{fold}/{mode}"] == sha_file(loc / "receipt.json")
        self.rotation = restore(loc, step)
        self.mode = mode
        self.forecast_weights.update(state_issuer=sha_file(__file__),
                                     state_operator=sha_file(ROOT / "recurrent_rotation.py"),
                                     state_fit=sha_file(loc / f"step{step}.pt"))

    @torch.inference_mode()
    def field(self, panel, captured):
        data = self.prepare_fields(panel, captured)
        scale = tuple(data.past.new_tensor(self.standard[k]) for k in ("center", "scale"))
        item, _ = packet(data, scale, None, self.context_heads["expert_aligned"])
        return rollout(self.rotation, item, self.mode).cpu()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--arm", choices=MODES, default="recurrent_one")
    cli.add_argument("--seed", choices=(42, 7, 109), type=int, default=42)
    cli.add_argument("--step", choices=(240, 480), type=int, default=480)
    cli.add_argument("--fold", choices=(0, 1, 2), type=int, default=0)
    cli.add_argument("--rate", choices=(1, 2), type=int)
    cli.add_argument("--input", type=Path)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--audit", action="store_true")
    args = cli.parse_args()
    if not args.audit and (args.input is None or args.rate is None or args.output is None or args.output.exists()):
        cli.error("Supply one observed physical window, its cadence, and an unused forecast path.")
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    model = StateIssuer(args.fold, args.seed, args.arm, args.step)
    if args.audit:
        args.role = "measured"
        audit(model, args, ROOT / "online")
    else:
        array = np.load(args.input, allow_pickle=False)
        if array.shape != (2, 20, 32, 64) or not np.isfinite(array).all():
            cli.error("Expected finite physical velocities of shape (2, 20, 32, 64).")
        x = torch.as_tensor(array, dtype=torch.float32, device="cuda").unsqueeze(0)
        forecast = model.correct(x, args.rate, *model.single_issue(x, args.rate))
        with args.output.open("xb") as stream:
            np.save(stream, forecast[0].numpy(), allow_pickle=False)


if __name__ == "__main__":
    main()
