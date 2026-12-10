"""Issue one causal diagonal-corrected forecast using the original frozen DiPred steps."""

import argparse
from pathlib import Path

import numpy as np
import torch

from acquire_poitiers import sha_file
from diagonal_model import ARMS, predict, prepare
from fit_diagonal_correction import AUX, ROOT, SHELF, aux, load
from fit_dictionary import packet
from issue_conditioned import ContextIssuer
from issue_forecast_stress import audit
from run_innovations import read_json
from train_prefix import configure


class DiagonalIssuer(ContextIssuer):
    def __init__(self, fold, seed, arm, step):
        super().__init__(fold, ("expert_aligned",))
        run = SHELF / str(seed)
        path = run / str(fold) / arm
        assert read_json(run / "receipt.json")["fits"][f"{fold}/{arm}"] == sha_file(path / "receipt.json")
        self.head = load(path, step)
        self.auxiliary = aux(fold, read_json(AUX / "receipt.json"))
        self.arm = arm
        self.forecast_weights.update(diagonal_issuer=sha_file(__file__),
                                     diagonal_model=sha_file(ROOT / "diagonal_model.py"),
                                     diagonal_fit=sha_file(path / f"step{step}.pt"),
                                     diagonal_aux=sha_file(AUX / str(fold) / "prefix.pt"))

    @torch.inference_mode()
    def field(self, panel, captured):
        data = self.prepare_fields(panel, captured)
        scale = tuple(data.past.new_tensor(self.standard[k]) for k in ("center", "scale"))
        item, _ = packet(data, scale, None, self.context_heads["expert_aligned"])
        return predict(self.head, prepare(item, self.auxiliary), self.arm)[0].cpu()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--arm", choices=ARMS, default=ARMS[0])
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
    model = DiagonalIssuer(args.fold, args.seed, args.arm, args.step)
    if args.audit:
        args.role = "measured"
        audit(model, args, ROOT / "online")
    else:
        x = np.load(args.input, allow_pickle=False)
        if x.shape != (2, 20, 32, 64) or not np.isfinite(x).all():
            cli.error("Expected a finite physical velocity array shaped (2, 20, 32, 64).")
        x = torch.as_tensor(x, dtype=torch.float32, device="cuda").unsqueeze(0)
        forecast = model.correct(x, args.rate, *model.single_issue(x, args.rate))
        with args.output.open("xb") as stream:
            np.save(stream, forecast[0].numpy(), allow_pickle=False)


if __name__ == "__main__":
    main()
