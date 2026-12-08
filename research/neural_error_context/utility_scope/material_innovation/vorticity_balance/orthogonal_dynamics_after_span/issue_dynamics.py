"""Issue one 20-frame increment from an observed window and one native DiPred trajectory."""

import argparse
from pathlib import Path

import numpy as np
import torch

from acquire_poitiers import sha_file
from dynamic_model import MODES, predict
from fit_diagonal_correction import AUX, aux
from fit_dictionary import STEPS, packet
from fit_dynamics import OUT, ROOT, SPAN, load, prepare_input, span_head
from issue_conditioned import ContextIssuer
from issue_forecast_stress import audit
from run_innovations import read_json
from train_prefix import configure


class DynamicsIssuer(ContextIssuer):
    def __init__(self, fold, seed, arm, step):
        super().__init__(fold, ("expert_aligned",))
        run = OUT / str(seed)
        path = run / str(fold) / arm
        assert sha_file(path / "receipt.json") == read_json(run / "receipt.json")["fits"][f"{fold}/{arm}"]
        self.head = load(path, step)
        self.anchor = span_head(fold, read_json(SPAN / "receipt.json"))
        self.auxiliary = aux(fold, read_json(AUX / "receipt.json"))
        self.arm = arm
        self.forecast_weights.update(
            dynamics_issuer=sha_file(__file__),
            dynamics_model=sha_file(ROOT / "dynamic_model.py"),
            dynamics_geometry=sha_file(ROOT / "intersection.py"),
            dynamics_fit=sha_file(path / f"step{step}.pt"),
            dynamics_anchor=sha_file(SPAN / str(fold) / "span_trained" / "step480.pt"),
            dynamics_auxiliary=sha_file(AUX / str(fold) / "prefix.pt"),
        )

    @torch.inference_mode()
    def field(self, panel, captured):
        data = self.prepare_fields(panel, captured)
        scale = tuple(data.past.new_tensor(self.standard[k]) for k in ("center", "scale"))
        legal, _ = packet(data, scale, None, self.context_heads["expert_aligned"])
        return predict(self.head, prepare_input(legal, self.auxiliary, self.anchor), self.arm)[0].cpu()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--arm", choices=MODES, default=MODES[0])
    cli.add_argument("--seed", choices=(42, 7, 109), type=int, default=42)
    cli.add_argument("--step", choices=STEPS, type=int, default=480)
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
    model = DynamicsIssuer(args.fold, args.seed, args.arm, args.step)
    if args.audit:
        args.role = "measured"
        audit(model, args, ROOT / "online")
        return
    x = np.load(args.input, allow_pickle=False)
    if x.shape != (2, 20, 32, 64) or not np.isfinite(x).all():
        cli.error("Expected a finite physical velocity array shaped (2, 20, 32, 64).")
    observed = torch.as_tensor(x, dtype=torch.float32, device="cuda").unsqueeze(0)
    forecast = model.correct(observed, args.rate, *model.single_issue(observed, args.rate))
    with args.output.open("xb") as stream:
        np.save(stream, forecast[0].numpy(), allow_pickle=False)


if __name__ == "__main__":
    main()
