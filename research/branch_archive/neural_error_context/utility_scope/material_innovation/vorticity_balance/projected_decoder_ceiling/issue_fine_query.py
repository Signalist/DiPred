"""Issue a trained fine-grid query with one untouched Native trajectory."""

import argparse
from pathlib import Path

import numpy as np
import torch

from acquire_poitiers import sha_file
from actual_transfer_model import bundle
from episode_model import build_inputs
from fine_query import ARMS, design
from fit_fine_query import ARTIFACTS
from fit_forecast_stress import direct
from fit_joint_risk import HISTORY_FITS, by_rate
from fit_pair_state import load
from fit_predictor_span import ROOT as SPAN, predict, restore
from fit_residual_coordinates import coefficients
from fit_two_forecasts import data_profile
from fit_zero_native_pair import strict_inputs
from issue_forecast_stress import audit
from issue_pair_state import PairIssuer
from regime_data import HISTORY
from response_reliability import ResponseInputs
from run_innovations import read_json
from train_prefix import configure

ROOT = Path(__file__).resolve().parent


class FineQueryIssuer(PairIssuer):
    def __init__(self, fold, modes):
        super().__init__(fold, 42, "measured", "pair_mse", 960)
        h = HISTORY_FITS / str(fold) / "pair_mse"
        assert sha_file(h/"receipt.json") == read_json(HISTORY_FITS/"receipt.json")["fits"][f"{fold}/pair_mse"]
        self.pure_expert = load(h, 960)
        self.coeff = coefficients(fold)
        self.forecast_weights.update(pure_history_expert=sha_file(h/"step960.pt"), fine_query_issuer=sha_file(__file__))
        self.grid_heads = {}
        for mode in modes:
            root = SPAN/"42_480" if mode == "inverse_span" else ARTIFACTS
            path = root/str(fold)/mode
            assert sha_file(path/"receipt.json") == read_json(root/"receipt.json")["fits"][f"{fold}/{mode}"]
            self.grid_heads[mode] = restore(path, 480)
            self.forecast_weights[mode] = sha_file(path/"step480.pt")

    @torch.inference_mode()
    def prepare_fields(self, panel, packet):
        x = panel.data["x"]
        meta = panel.data["rows"]
        rate = x.new_tensor(meta.rate.to_numpy())
        refs = panel.data["refs"]
        main = super().field(panel, packet).to(x)
        native = refs["native"]
        history = direct(self.pure_expert, strict_inputs(x, refs[HISTORY], rate, self.proxy))
        profile = ResponseInputs.from_episode(build_inputs(x, rate, main, native, history, packet[0], self.proxy))
        state, motion, direction = data_profile(panel, slice(None), profile, main, history)
        return bundle(x, rate, native, main, history, state, motion, direction, *(by_rate(meta,c) for c in self.coeff))

    @torch.inference_mode()
    def fields(self, data):
        queries = design(data) if any(mode in ARMS for mode in self.grid_heads) else {}
        return {arm: predict(net, queries.get(arm, data), 0, "inverse_span")[0].cpu()
                for arm, net in self.grid_heads.items()}

    def field(self, panel, packet):
        point, = self.fields(self.prepare_fields(panel, packet)).values()
        return point


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--arm", choices=("inverse_span", *ARMS), default="fine_actual")
    cli.add_argument("--fold", type=int, choices=(0,1,2), default=0)
    cli.add_argument("--audit", action="store_true")
    cli.add_argument("--input", type=Path)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--rate", type=int, choices=(1,2))
    args = cli.parse_args()
    if not args.audit and (args.input is None or args.rate is None or args.output is None or args.output.exists()):
        cli.error("Supply one observed physical window, its cadence, and an unused output.")
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    forecaster = FineQueryIssuer(args.fold, (args.arm,))
    if args.audit:
        args.role, args.seed, args.step = "measured", 42, 480
        audit(forecaster, args, ROOT/"online")
    else:
        sample = np.load(args.input, allow_pickle=False)
        if sample.shape != (2,20,32,64) or not np.isfinite(sample).all():
            cli.error("Expected a finite velocity array with shape (2,20,32,64).")
        x = torch.as_tensor(sample, dtype=torch.float32, device="cuda").unsqueeze(0)
        point = forecaster.correct(x, args.rate, *forecaster.single_issue(x, args.rate))
        with args.output.open("xb") as file:
            np.save(file, point[0].numpy(), allow_pickle=False)
