"""Issue one neural phase correction from a single original DiPred trajectory."""

import argparse
from pathlib import Path

import numpy as np
import torch

from acquire_poitiers import sha_file
from fit_dictionary import STEPS, packet
from fit_pairs import AUX, auxiliary
from fit_phase_error import OUT, ROOT, load
from issue_conditioned import ContextIssuer
from issue_forecast_stress import audit
from phase_direction_model import ARMS, predict, prepare
from run_innovations import read_json
from train_prefix import configure


class PhaseIssuer(ContextIssuer):
    def __init__(self, fold, seed, arm, checkpoint):
        super().__init__(fold, ("expert_aligned",))
        run = OUT/str(seed)
        branch = run/str(fold)/arm
        assert sha_file(branch/"receipt.json") == read_json(run/"receipt.json")["fits"][f"{fold}/{arm}"]
        self.head = load(branch, checkpoint)
        self.models = auxiliary(fold, read_json(AUX/"receipt.json"))
        self.arm = arm
        self.forecast_weights.update(
            local_phase_issuer=sha_file(__file__), local_phase_code=sha_file(ROOT/"phase_direction_model.py"),
            local_phase_head=sha_file(branch/f"step{checkpoint}.pt"),
            forward_aux=sha_file(AUX/str(fold)/"forward/prefix.pt"),
            backward_aux=sha_file(AUX/str(fold)/"backward/prefix.pt"),
        )

    @torch.inference_mode()
    def field(self, panel, captured):
        data = self.prepare_fields(panel, captured)
        scale = tuple(data.past.new_tensor(self.standard[name]) for name in ("center", "scale"))
        item, point = packet(data, scale, None, self.context_heads["expert_aligned"])
        prepared = prepare(item, point, panel.data["x"], self.models)
        return predict(self.head, prepared, self.arm)[0].cpu()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--arm", choices=ARMS, default=ARMS[0])
    cli.add_argument("--seed", type=int, choices=(42, 7, 109), default=42)
    cli.add_argument("--step", type=int, choices=STEPS, default=480)
    cli.add_argument("--fold", type=int, choices=(0, 1, 2), default=0)
    cli.add_argument("--rate", type=int, choices=(1, 2))
    cli.add_argument("--input", type=Path)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--audit", action="store_true")
    args = cli.parse_args()
    if not args.audit and (args.input is None or args.output is None or args.output.exists() or args.rate is None):
        cli.error("Supply an observed window, the acquisition cadence and an unused output path.")
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    model = PhaseIssuer(args.fold, args.seed, args.arm, args.step)
    if args.audit:
        args.role = "measured"
        audit(model, args, ROOT/"online")
        return
    x = np.load(args.input, allow_pickle=False)
    if x.shape != (2, 20, 32, 64) or not np.isfinite(x).all():
        cli.error("Expected finite physical velocity with shape (2, 20, 32, 64).")
    window = torch.as_tensor(x, dtype=torch.float32, device="cuda").unsqueeze(0)
    result = model.correct(window, args.rate, *model.single_issue(window, args.rate))
    with args.output.open("xb") as stream:
        np.save(stream, result[0].numpy(), allow_pickle=False)


if __name__ == "__main__":
    main()
