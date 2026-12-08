"""Issue one projected-support prediction from a single untouched DiPred trajectory."""

import argparse
from pathlib import Path

import numpy as np
import torch

from acquire_poitiers import sha_file
from actual_transfer_model import bundle
from episode_model import build_inputs
from fit_forecast_stress import direct
from fit_joint_risk import HISTORY_FITS, by_rate
from fit_pair_state import load
from fit_predictor_span import STEPS, predict, restore
from fit_residual_coordinates import coefficients
from fit_two_forecasts import data_profile
from fit_zero_native_pair import strict_inputs
from issue_forecast_stress import audit
from issue_pair_state import PairIssuer
from projected_context import ARMS, representations
from regime_data import HISTORY
from response_reliability import ResponseInputs
from run_innovations import read_json
from train_prefix import configure

ROOT = Path(__file__).resolve().parent


class ProjectedSupportIssuer(PairIssuer):
    def __init__(self, fold, arm, step):
        super().__init__(fold, 42, "measured", "pair_mse", 960)
        expert = HISTORY_FITS / str(fold) / "pair_mse"
        expected = read_json(HISTORY_FITS/"receipt.json")["fits"][f"{fold}/pair_mse"]
        assert sha_file(expert/"receipt.json") == expected
        self.pure_expert = load(expert, 960)
        self.coeff = coefficients(fold)
        fitted = ROOT / "fit"
        path = fitted / str(fold) / arm
        assert sha_file(path/"receipt.json") == read_json(fitted/"receipt.json")["fits"][f"{fold}/{arm}"]
        self.head = restore(path, step)
        self.mode = arm
        self.forecast_weights.update(pure_history_expert=sha_file(expert/"step960.pt"),
                                     support_readout=sha_file(path/f"step{step}.pt"),
                                     support_issuer=sha_file(__file__))

    @torch.inference_mode()
    def field(self, panel, packet):
        x = panel.data["x"]
        meta = panel.data["rows"]
        rate = x.new_tensor(meta.rate.to_numpy())
        references = panel.data["refs"]
        main = super().field(panel, packet).to(x)
        native = references["native"]
        history = direct(self.pure_expert, strict_inputs(x, references[HISTORY], rate, self.proxy))
        profile = ResponseInputs.from_episode(build_inputs(x, rate, main, native, history, packet[0], self.proxy))
        state, motion, direction = data_profile(panel, slice(None), profile, main, history)
        issued = bundle(x, rate, native, main, history, state, motion, direction,
                        *(by_rate(meta, c) for c in self.coeff))
        candidates, _ = representations(issued, self.proxy)
        return predict(self.head, candidates[self.mode], 0, "inverse_span")[0].cpu()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--arm", choices=ARMS, default="projected")
    cli.add_argument("--fold", type=int, choices=(0, 1, 2), default=0)
    cli.add_argument("--step", type=int, choices=STEPS, default=480)
    cli.add_argument("--audit", action="store_true")
    cli.add_argument("--input", type=Path)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--rate", type=int, choices=(1, 2))
    args = cli.parse_args()
    if not args.audit and (args.input is None or args.rate is None or args.output is None or args.output.exists()):
        cli.error("Supply one observed physical window, its cadence, and an unused output.")
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    forecaster = ProjectedSupportIssuer(args.fold, args.arm, args.step)
    if args.audit:
        args.role, args.seed = "measured", 42
        audit(forecaster, args, ROOT / "online")
    else:
        sample = np.load(args.input, allow_pickle=False)
        if sample.shape != (2, 20, 32, 64) or not np.isfinite(sample).all():
            cli.error("Expected a finite velocity array with shape (2,20,32,64).")
        x = torch.as_tensor(sample, dtype=torch.float32, device="cuda").unsqueeze(0)
        point = forecaster.correct(x, args.rate, *forecaster.single_issue(x, args.rate))
        with args.output.open("xb") as output:
            np.save(output, point[0].numpy(), allow_pickle=False)
