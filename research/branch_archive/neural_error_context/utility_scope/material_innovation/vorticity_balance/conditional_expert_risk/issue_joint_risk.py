"""Issue conditional expert-risk points from one original DiPred trajectory."""

import argparse
from pathlib import Path

import numpy as np
import torch

from acquire_poitiers import sha_file
from episode_model import build_inputs
from expert_risk import ARMS, context, issue_from_weights, predict, risks
from fit_forecast_stress import direct
from fit_joint_risk import ROOT, STEPS, HISTORY_FITS, by_rate, restore
from fit_pair_state import load, observed_motion
from fit_zero_native_pair import strict_inputs
from issue_forecast_stress import audit
from issue_pair_state import PairIssuer
from regime_data import HISTORY
from response_reliability import ResponseInputs
from run_innovations import read_json
from score_components import checked
from train_prefix import configure
from two_forecast_operator import profile_for_two


class JointRiskIssuer(PairIssuer):
    def __init__(self, fold, seed, arm, step, budget=960):
        super().__init__(fold, 42, "measured", "pair_mse", 960)
        branch = HISTORY_FITS / str(fold) / "pair_mse"
        assert sha_file(branch / "receipt.json") == read_json(HISTORY_FITS / "receipt.json")["fits"][f"{fold}/pair_mse"]
        self.pure_point = load(branch, 960)
        self.forecast_weights["pure_history_expert"] = sha_file(branch / "step960.pt")
        self.location = ROOT / "fits" / f"{seed}_{budget}"
        self.fold = fold
        scanned = checked(self.location, "source_coefficients.csv").query("fold==@fold")
        expected = list(range(1, 21))
        self.scales = {}
        for label in ("weight", "mean_second_moment", "inverse_weight"):
            options = {}
            for k in (1, 2):
                p = scanned[scanned.rate.eq(k)].sort_values("lead")
                assert p.lead.tolist() == expected
                options[k] = torch.as_tensor(p[label].to_numpy(), dtype=torch.float32, device="cuda")
            self.scales[label] = options
        self.select(arm, step)
        self.forecast_weights["source_coefficients"] = sha_file(self.location / "source_coefficients.csv")

    def select(self, arm, step):
        branch = self.location / str(self.fold) / arm
        proof = read_json(self.location / "receipt.json")["fits"]
        assert sha_file(branch / "receipt.json") == proof[f"{self.fold}/{arm}"]
        self.model = restore(branch, step)
        self.current_mode = arm
        self.forecast_weights[arm] = sha_file(branch / f"step{step}.pt")

    @torch.inference_mode()
    def pack(self, panel, packet):
        x = panel.data["x"]
        meta = panel.data["rows"]
        rates = x.new_tensor(meta.rate.to_numpy())
        b, h = (panel.data["refs"][k] for k in ("native", HISTORY))
        a = super().field(panel, packet).to(x)
        history = direct(self.pure_point, strict_inputs(x, h, rates, self.proxy))
        result = ResponseInputs.from_episode(build_inputs(x, rates, a, b, history, packet[0], self.proxy))
        z = profile_for_two(result, x, rates, a, history, b)
        m = observed_motion(panel, slice(None), z)
        return context(z, m, history - a, by_rate(meta, self.scales["weight"]).clamp(0, 1),
                       by_rate(meta, self.scales["mean_second_moment"]))

    @torch.inference_mode()
    def field(self, panel, packet):
        return predict(self.model, self.pack(panel, packet), self.current_mode)[0].cpu()

    def alternative(self, panel, z):
        w = by_rate(panel.data["rows"], self.scales["inverse_weight"])
        return issue_from_weights(z, w).cpu()

    @torch.inference_mode()
    def remove_covariance(self, z):
        assert self.current_mode == "joint_signed"
        _, weight, moment = predict(self.model, z, self.current_mode)
        a, h, _ = risks(moment, (weight - z.weight) * z.energy, z.energy, z.weight)
        return issue_from_weights(z, a / (a + h).clamp_min(1e-9)).cpu()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--fold", type=int, choices=(0, 1, 2), default=0)
    cli.add_argument("--seed", type=int, choices=(42, 7, 109), default=42)
    cli.add_argument("--arm", choices=ARMS, default="joint_signed")
    cli.add_argument("--step", type=int, choices=STEPS, default=960)
    cli.add_argument("--budget", type=int, choices=STEPS, default=960)
    cli.add_argument("--input", type=Path)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--rate", choices=(1, 2), type=int)
    cli.add_argument("--audit", action="store_true")
    args = cli.parse_args()
    if args.step > args.budget:
        cli.error("Checkpoint exceeds the training budget.")
    if not args.audit and (args.input is None or args.output is None or args.rate is None or args.output.exists()):
        cli.error("Supply one past observation window, its cadence, and an unused output path.")
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    issuer = JointRiskIssuer(args.fold, args.seed, args.arm, args.step, args.budget)
    if args.audit:
        args.role = "measured"
        audit(issuer, args, ROOT / "online")
    else:
        obs = np.load(args.input, allow_pickle=False)
        if obs.shape != (2, 20, 32, 64) or not np.isfinite(obs).all():
            cli.error("Expected finite physical velocity with shape (2, 20, 32, 64).")
        x = torch.as_tensor(obs, device="cuda", dtype=torch.float32).unsqueeze(0)
        y = issuer.correct(x, args.rate, *issuer.single_issue(x, args.rate))
        with args.output.open("xb") as file:
            np.save(file, y[0].numpy(), allow_pickle=False)
