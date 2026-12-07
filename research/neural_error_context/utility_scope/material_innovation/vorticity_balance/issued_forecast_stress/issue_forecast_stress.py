"""Issue one 20-frame correction from one untouched Native DiPred trajectory."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire import CACHE
from acquire_poitiers import sha_file
from episode_model import build_inputs
from fit_forecast_stress import ROOT, ARMS, STEPS
from fit_horizon_state import save_receipt
from fit_pair_state import load, observed_motion
from forecast_stress import predict
from hidden_cache import HiddenArchive
from issue_pair_state import PairIssuer
from issue_prospective_band import TIMES
from measured_replay import PIV, observations
from regime_data import HISTORY
from response_reliability import ResponseInputs
from ridge_data import FOLDS
from run_innovations import read_json
from train_prefix import configure


class StressIssuer(PairIssuer):
    def __init__(self, fold, seed, role, arm, step, budget=960):
        super().__init__(fold, 42, role, "pair_mse", 960)
        path = ROOT / "fits" / f"{role}_{seed}_{budget}"
        fitted = read_json(path / "receipt.json")
        branch = path / str(fold) / arm
        assert sha_file(branch / "receipt.json") == fitted["fits"][f"{fold}/{arm}"]
        self.response = load(branch, step)
        self.response_mode = arm
        self.forecast_weights[arm] = sha_file(branch / f"step{step}.pt")

    def profile(self, panel, packet):
        x = panel.data["x"]
        rate = x.new_tensor(panel.data["rows"].rate.to_numpy())
        refs = panel.data["refs"]
        point = super().field(panel, packet).to(x)
        data = build_inputs(x, rate, point, refs["native"], refs[HISTORY], packet[0], self.proxy)
        return ResponseInputs.from_episode(data)

    def respond(self, panel, profile, arm):
        if arm == "motion":
            profile = observed_motion(panel, slice(None), profile)
        return (profile.anchor + predict(self.response, profile, arm)).cpu()

    @torch.inference_mode()
    def field(self, panel, packet):
        return self.respond(panel, self.profile(panel, packet), self.response_mode)


def audit(system, args, root=ROOT / "online"):
    archive = HiddenArchive()
    pools, observed = observations()
    trial = pools["measured_original"]
    anchor = PIV / "recenter/issue.json"
    old = read_json(anchor)
    path = CACHE / old["cache"]
    assert sha_file(path) == old["tensor"] and old["targets_read"] == 0
    saved = torch.load(path, map_location="cpu", weights_only=False)
    keys = ["file", "group", "boundary", "rate"]
    assert trial["rows"][keys].to_dict("records") == [{k: row[k] for k in keys} for row in saved["rows"]]
    point = saved["centres"][str(args.fold)][:, 0]
    checks = []
    for rate, block in trial["rows"][trial["rows"].group.isin(FOLDS[args.fold])].groupby("rate"):
        ids = block.index[:1].tolist()
        x = trial["x"][ids].cuda().contiguous()
        known = tuple(v[ids].cuda() for v in (trial["refs"]["native"], trial["refs"][HISTORY], point))
        expected = system.correct(x, int(rate), known, archive.lookup(x))
        torch.cuda.synchronize()
        start = perf_counter()
        issued, packet = system.single_issue(x, int(rate))
        torch.cuda.synchronize()
        middle = perf_counter()
        actual = system.correct(x, int(rate), issued, packet)
        torch.cuda.synchronize()
        error = (actual - expected).square().mean().sqrt().item()
        assert error < 2e-4
        checks.append(dict(file=block.iloc[0].file, rate=int(rate), rms_delta_m_s=error,
                           frozen_issue_ms=1000 * (middle - start), correction_ms=1000 * (perf_counter() - middle)))
    out = root / f"{args.role}_{args.seed}_{args.arm}_{args.step}"
    out.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(checks).to_csv(out / "windows.csv", index=False)
    save_receipt(out, "receipt.json", code=sha_file(__file__), anchor=sha_file(anchor), observations=observed,
                 forecaster=system.forecast_weights, native_stages=TIMES,
                 future_labels_read=0, new_native_denoises=len(TIMES) * len(checks), new_confirmation_opened=0)
    print(pd.DataFrame(checks).to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--rate", choices=(1, 2), type=int)
    parser.add_argument("--fold", choices=(0, 1, 2), type=int, default=0)
    parser.add_argument("--seed", choices=(42, 7, 109), type=int, default=42)
    parser.add_argument("--role", choices=("measured", "mixed"), default="measured")
    parser.add_argument("--arm", choices=ARMS, default="matched")
    parser.add_argument("--budget", choices=STEPS, type=int, default=960)
    parser.add_argument("--step", choices=STEPS, type=int, default=960)
    parser.add_argument("--audit", action="store_true")
    opts = parser.parse_args()
    if opts.step > opts.budget:
        parser.error("Checkpoint exceeds the training budget.")
    if not opts.audit and (opts.input is None or opts.output is None or opts.rate is None or opts.output.exists()):
        parser.error("Supply one observation window, its cadence, and an unused output path.")
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    system = StressIssuer(opts.fold, opts.seed, opts.role, opts.arm, opts.step, opts.budget)
    if opts.audit:
        audit(system, opts)
    else:
        arr = np.load(opts.input, allow_pickle=False)
        if arr.shape != (2, 20, 32, 64) or not np.isfinite(arr).all():
            parser.error("Expected finite physical velocity with shape (2, 20, 32, 64).")
        past = torch.as_tensor(arr, device="cuda", dtype=torch.float32).unsqueeze(0)
        forecast = system.correct(past, opts.rate, *system.single_issue(past, opts.rate))
        with opts.output.open("xb") as f:
            np.save(f, forecast[0].numpy(), allow_pickle=False)
