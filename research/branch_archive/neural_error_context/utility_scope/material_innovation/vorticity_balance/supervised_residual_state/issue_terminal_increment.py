"""Issue the frozen learned free increment with one original native trajectory."""

import argparse
from pathlib import Path

import numpy as np
import torch

from acquire_poitiers import sha_file
from fit_dictionary import packet
from fit_supervised import ROOT
from fit_terminal import OUT, restore
from issue_conditioned import ContextIssuer
from issue_forecast_stress import audit
from run_innovations import read_json
from terminal_state import infer
from train_prefix import configure


class TerminalIssuer(ContextIssuer):
    def __init__(self, fold):
        super().__init__(fold, ("expert_aligned",))
        loc = OUT / str(fold) / "terminal_aligned"
        assert read_json(OUT / "receipt.json")["fits"][f"{fold}/terminal_aligned"] == sha_file(loc / "receipt.json")
        self.state_model = restore(loc, 480)
        self.forecast_weights.update(terminal_issuer=sha_file(__file__), terminal_fit=sha_file(loc / "step480.pt"),
                                     terminal_code=sha_file(ROOT / "terminal_state.py"))

    @torch.inference_mode()
    def field(self, panel, captured):
        data = self.prepare_fields(panel, captured)
        scale = tuple(data.past.new_tensor(self.standard[k]) for k in ("center", "scale"))
        item, p = packet(data, scale, None, self.context_heads["expert_aligned"])
        _, internal = captured
        return (p+infer(self.state_model, item, internal.to(p)[:, :, -1])).cpu()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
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
    model = TerminalIssuer(args.fold)
    if args.audit:
        args.role, args.seed, args.step, args.arm = "measured", 42, 480, "free_terminal_aligned"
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
