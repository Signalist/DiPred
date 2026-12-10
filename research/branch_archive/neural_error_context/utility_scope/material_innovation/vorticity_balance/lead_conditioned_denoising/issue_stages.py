"""Issue a lead-conditioned forecast using one observed window and one native trajectory."""

import argparse
from pathlib import Path

import numpy as np
import torch

from acquire_poitiers import sha_file
from fit_diagonal_correction import AUX, aux
from fit_dictionary import STEPS, packet
from fit_dynamics import SPAN, prepare_input, span_head
from fit_stages import OUT, ROOT, forecast, restore
from issue_conditioned import ContextIssuer
from issue_forecast_stress import audit
from run_innovations import read_json
from stage_readout import Stages
from train_prefix import configure

ONLINE = ("aligned_stage", "physical_stage", "energy_stage")


class StageIssuer(ContextIssuer):
    def __init__(self, fold, arm, step):
        super().__init__(fold, ("expert_aligned",))
        path = OUT / str(fold) / arm
        assert sha_file(path / "receipt.json") == read_json(OUT / "receipt.json")["fits"][f"{fold}/{arm}"]
        self.arm = arm
        self.head = restore(path, step)
        self.anchor = span_head(fold, read_json(SPAN / "receipt.json"))
        self.auxiliary = aux(fold, read_json(AUX / "receipt.json"))
        self.forecast_weights.update(
            stage_issuer=sha_file(__file__),
            stage_readout=sha_file(ROOT / "stage_readout.py"),
            stage_fit=sha_file(path / f"step{step}.pt"),
            stage_anchor=sha_file(SPAN / str(fold) / "span_trained" / "step480.pt"),
            stage_auxiliary=sha_file(AUX / str(fold) / "prefix.pt"),
        )

    @torch.inference_mode()
    def field(self, panel, captured):
        data = self.prepare_fields(panel, captured)
        scale = tuple(data.past.new_tensor(self.standard[k]) for k in ("center", "scale"))
        legal, _ = packet(data, scale, None, self.context_heads["expert_aligned"])
        issued = prepare_input(legal, self.auxiliary, self.anchor)
        clean, hidden = captured
        inputs = Stages(issued, clean.diff(dim=1).transpose(1, 2), hidden.diff(dim=2), None)
        return forecast(self.head, inputs, self.arm)[0].cpu()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--arm", choices=ONLINE, default=ONLINE[0])
    cli.add_argument("--step", choices=STEPS, type=int, default=480)
    cli.add_argument("--fold", choices=(0, 1, 2), type=int, default=0)
    cli.add_argument("--rate", choices=(1, 2), type=int)
    cli.add_argument("--input", type=Path)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--audit", action="store_true")
    args = cli.parse_args()
    if not args.audit and (args.input is None or args.rate is None or args.output is None or args.output.exists()):
        cli.error("Supply an observed physical window, its cadence, and an unused forecast path.")
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    model = StageIssuer(args.fold, args.arm, args.step)
    if args.audit:
        args.role, args.seed = "measured", 42
        audit(model, args, ROOT / "online")
        return
    x = np.load(args.input, allow_pickle=False)
    if x.shape != (2, 20, 32, 64) or not np.isfinite(x).all():
        cli.error("Expected a finite physical velocity array shaped (2, 20, 32, 64).")
    observed = torch.as_tensor(x, dtype=torch.float32, device="cuda").unsqueeze(0)
    issued = model.correct(observed, args.rate, *model.single_issue(observed, args.rate))
    with args.output.open("xb") as stream:
        np.save(stream, issued[0].numpy(), allow_pickle=False)


if __name__ == "__main__":
    main()
