"""Issue a two-forecast neural correction from one untouched Native trajectory."""

import argparse
from pathlib import Path

import numpy as np
import torch

from acquire_poitiers import sha_file
from episode_model import build_inputs
from fit_pair_state import ROOT as PRIOR, load
from fit_two_forecasts import ROOT, ARMS, STEPS, restore
from fit_zero_native_pair import strict_inputs
from issue_forecast_stress import audit
from issue_pair_state import PairIssuer
from regime_data import HISTORY
from response_reliability import ResponseInputs
from fit_pair_state import observed_motion
from run_innovations import read_json
from train_prefix import configure
from two_forecast_operator import predict_two, profile_for_two


class TwoForecastIssuer(PairIssuer):
    def __init__(self, fold, seed, arm, step, budget):
        super().__init__(fold, 42, "measured", "pair_mse", 960)
        root = PRIOR / "strict_zero_native"
        history = root / str(fold) / "pair_mse"
        assert sha_file(history / "receipt.json") == read_json(root / "receipt.json")["fits"][f"{fold}/pair_mse"]
        self.history_expert = load(history, 960)
        self.forecast_weights["pure_history_expert"] = sha_file(history / "step960.pt")
        root = ROOT / f"{seed}_{budget}"
        path = root / str(fold) / arm
        assert sha_file(path / "receipt.json") == read_json(root / "receipt.json")["fits"][f"{fold}/{arm}"]
        self.merge = restore(path, step)
        self.forecast_weights[arm] = sha_file(path / f"step{step}.pt")
        self.merge_mode = arm

    @torch.inference_mode()
    def field(self, panel, packet):
        x = panel.data["x"]
        rate = x.new_tensor(panel.data["rows"].rate.to_numpy())
        b, h = (panel.data["refs"][key] for key in ("native", HISTORY))
        a = super().field(panel, packet).to(x)
        history = strict_inputs(x, h, rate, self.proxy)
        h = h + self.history_expert(*history.view(slice(None), "response_signed"), "response_parallel")[0]
        episode = ResponseInputs.from_episode(build_inputs(x, rate, a, b, h, packet[0], self.proxy))
        features = profile_for_two(episode, x, rate, a, h, b)
        if self.merge_mode == "motion_mix":
            features = observed_motion(panel, slice(None), features)
        return predict_two(self.merge, features, h - a, self.merge_mode)[0].cpu()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--rate", choices=(1, 2), type=int)
    cli.add_argument("--fold", choices=(0, 1, 2), type=int, default=0)
    cli.add_argument("--seed", choices=(42, 7, 109), type=int, default=42)
    cli.add_argument("--arm", choices=ARMS, default="signed_mix")
    cli.add_argument("--budget", choices=STEPS, type=int, default=960)
    cli.add_argument("--step", choices=STEPS, type=int, default=960)
    cli.add_argument("--audit", action="store_true")
    opts = cli.parse_args()
    if opts.step > opts.budget:
        cli.error("Checkpoint exceeds the training budget.")
    if not opts.audit and (opts.input is None or opts.output is None or opts.rate is None or opts.output.exists()):
        cli.error("Supply one observed window, its cadence, and an unused output path.")
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    issuer = TwoForecastIssuer(opts.fold, opts.seed, opts.arm, opts.step, opts.budget)
    if opts.audit:
        opts.role = "measured"
        audit(issuer, opts, ROOT / "online")
    else:
        arr = np.load(opts.input, allow_pickle=False)
        if arr.shape != (2, 20, 32, 64) or not np.isfinite(arr).all():
            cli.error("Expected finite physical velocity of shape (2, 20, 32, 64).")
        x = torch.as_tensor(arr, device="cuda", dtype=torch.float32).unsqueeze(0)
        y = issuer.correct(x, opts.rate, *issuer.single_issue(x, opts.rate))
        with opts.output.open("xb") as f:
            np.save(f, y[0].numpy(), allow_pickle=False)
