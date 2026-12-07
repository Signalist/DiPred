"""Issue a physical residual corrector from one untouched DiPred prediction."""

import argparse
from pathlib import Path

import numpy as np
import torch

from acquire_poitiers import sha_file
from episode_model import build_inputs
from fit_forecast_stress import direct
from fit_frame_average import ARMS as FRAME, ROOT as FRAMES, inference as issue_frames
from fit_joint_risk import HISTORY_FITS, by_rate
from fit_pair_state import load, observed_motion
from fit_residual_coordinates import ROOT, coefficients, restore as read_coordinate
from fit_state_transport import ROOT as TRANSPORT, grids, issue as issue_state, restore as read_state
from fit_zero_native_pair import strict_inputs
from issue_forecast_stress import audit
from issue_pair_state import PairIssuer
from regime_data import HISTORY
from residual_coordinates import ARMS, STEPS, make_bundle, issue as issue_coordinate
from response_reliability import ResponseInputs
from run_innovations import read_json
from state_transport import ARMS as STATE
from train_prefix import configure
from two_forecast_operator import profile_for_two

MODES = {"coordinate": ARMS, "transport": STATE, "average": FRAME}


class ObservedCoordinateIssuer(PairIssuer):
    def __init__(self, fold, seed, family, arm, step, budget):
        super().__init__(fold, 42, "measured", "pair_mse", 960)
        self.fold, self.seed = fold, seed
        h = HISTORY_FITS / str(fold) / "pair_mse"
        assert sha_file(h / "receipt.json") == read_json(HISTORY_FITS / "receipt.json")["fits"][f"{fold}/pair_mse"]
        self.pure_expert = load(h, 960)
        self.forecast_weights["pure_history_expert"] = sha_file(h / "step960.pt")
        self.coeff = coefficients(fold)[0]
        self.select(family, arm, step, budget)

    def select(self, family, arm, step, budget):
        shelves = {"coordinate": ROOT / "fits", "transport": TRANSPORT, "average": FRAMES}
        group = shelves[family] / f"{self.seed}_{budget}"
        model = group / str(self.fold) / arm
        assert sha_file(model / "receipt.json") == read_json(group / "receipt.json")["fits"][f"{self.fold}/{arm}"]
        self.corrector = (read_state if family == "transport" else read_coordinate)(model, step)
        self.forecast_weights[arm] = sha_file(model / f"step{step}.pt")
        self.family, self.mode = family, arm

    @torch.inference_mode()
    def prepare_bundle(self, panel, packet):
        x = panel.data["x"]
        references = panel.data["refs"]
        rates = x.new_tensor(panel.data["rows"].rate.to_numpy())
        h, b = references[HISTORY], references["native"]
        a = super().field(panel, packet).to(x)
        hist = direct(self.pure_expert, strict_inputs(x, h, rates, self.proxy))
        z = ResponseInputs.from_episode(build_inputs(x, rates, a, b, hist, packet[0], self.proxy))
        profile = profile_for_two(z, x, rates, a, hist, b)
        motion = observed_motion(panel, slice(None), profile)
        return make_bundle(x, rates, b, profile, motion, hist - a, by_rate(panel.data["rows"], self.coeff))

    @torch.inference_mode()
    def respond(self, data):
        if self.family == "coordinate":
            return issue_coordinate(self.corrector, data, self.mode)
        if self.family == "transport":
            return issue_state(self.corrector, data, grids(data, self.mode), self.mode)
        return issue_frames(self.corrector, data, self.mode)[0]

    @torch.inference_mode()
    def field(self, panel, packet):
        data = self.prepare_bundle(panel, packet)
        return (data.anchor + self.respond(data)).cpu()


if __name__ == "__main__":
    c = argparse.ArgumentParser(description=__doc__)
    c.add_argument("--family", choices=list(MODES), default="coordinate")
    c.add_argument("--arm")
    c.add_argument("--fold", type=int, choices=(0, 1, 2), default=0)
    c.add_argument("--seed", type=int, choices=(42, 7, 109), default=42)
    c.add_argument("--step", type=int, choices=STEPS)
    c.add_argument("--budget", type=int, choices=STEPS)
    c.add_argument("--audit", action="store_true")
    c.add_argument("--input", type=Path)
    c.add_argument("--output", type=Path)
    c.add_argument("--rate", type=int, choices=(1, 2))
    a = c.parse_args()
    a.arm = a.arm or MODES[a.family][0]
    a.budget = a.budget or (960 if a.family == "coordinate" else 480)
    a.step = a.step or a.budget
    if a.arm not in MODES[a.family] or a.step > a.budget:
        c.error("Choose a registered arm and valid checkpoint for the selected family.")
    if not a.audit and (a.input is None or a.rate is None or a.output is None or a.output.exists()):
        c.error("Supply one past observation window, its cadence, and an unused output.")
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    model = ObservedCoordinateIssuer(a.fold, a.seed, a.family, a.arm, a.step, a.budget)
    if a.audit:
        a.role = "measured"
        audit(model, a, ROOT / "online")
    else:
        sample = np.load(a.input, allow_pickle=False)
        if sample.shape != (2, 20, 32, 64) or not np.isfinite(sample).all():
            c.error("Expected finite physical velocity of shape (2,20,32,64).")
        x = torch.as_tensor(sample, dtype=torch.float32, device="cuda").unsqueeze(0)
        result = model.correct(x, a.rate, *model.single_issue(x, a.rate))
        with a.output.open("xb") as file:
            np.save(file, result[0].numpy(), allow_pickle=False)
