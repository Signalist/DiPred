"""Issue a response-corrected 20-frame forecast from one Native trajectory."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire import CACHE
from acquire_poitiers import sha_file
from episode_model import build_inputs
from fit_complement import predict as complement
from fit_complement_native import lawful
from fit_horizon_state import save_receipt
from fit_nested_ensemble import freeze_experts
from fit_response_reliability import ROOT, restore
from hidden_cache import HiddenArchive
from issue_episode import Captured, EpisodicIssuer
from issue_factor import FactorIssuer
from issue_prospective_band import TIMES
from measured_replay import PIV, observations
from regime_data import HISTORY
from response_reliability import ARMS, ResponseInputs
from ridge_data import FOLDS
from run_innovations import read_json
from train_prefix import configure


class ResponseIssuer(EpisodicIssuer):
    bind = FactorIssuer.bind

    def __init__(self, fold, role, arm):
        super().__init__(fold, 42, role, "prefix", "direct_moment", 480, 480)
        self.forecast_weights.pop("direct_moment")
        self.arm = arm
        root = ROOT / "fits" / f"{role}_42"
        path = root / str(fold) / arm
        assert sha_file(path/"receipt.json") == read_json(root/"receipt.json")["fits"][f"{fold}/{arm}"]
        self.net = restore(path, 480)
        self.forecast_weights[arm] = sha_file(path/"step480.pt")

    @torch.inference_mode()
    def correct_panel(self, panel, packet):
        x = panel.data["x"]
        clocks = x.new_tensor(panel.data["rows"].rate.to_numpy())
        known = panel.data["refs"]
        if self.role == "measured":
            pieces = freeze_experts(panel, Captured(x, packet), self.complete)
            point = panel.base() + pieces[:, 0] + pieces[:, 1]
        else:
            auxiliary = lawful(panel, self.cutoff, self.helper, "complement_native")
            point = panel.base() + complement(self.fine, auxiliary, "high_history").to(x)
        episode = build_inputs(x, clocks, point, known["native"], known[HISTORY], packet[0], self.proxy)
        data = ResponseInputs.from_episode(episode)
        delta, *_ = self.net(*data.view(slice(None), self.arm), self.arm)
        value = point + delta
        assert value.shape == x.shape and value.isfinite().all()
        return value.cpu()

    @torch.inference_mode()
    def correct(self, x, rate, legal, packet):
        panel = self.bind(x, rate, legal, pd.DataFrame(dict(rate=[rate]*len(x))))
        return self.correct_panel(panel, packet)


def audit(model, args):
    archive = HiddenArchive()
    pools, identity = observations()
    data = pools["measured_original"]
    prior = PIV / "recenter" / "issue.json"
    receipt = read_json(prior)
    cache = CACHE / receipt["cache"]
    assert sha_file(cache) == receipt["tensor"] and receipt["targets_read"] == 0
    recorded = torch.load(cache, map_location="cpu", weights_only=False)
    keys = ["file","group","boundary","rate"]
    assert data["rows"][keys].to_dict("records") == [{k:r[k] for k in keys} for r in recorded["rows"]]
    values = recorded["centres"][str(args.fold)][:, 0]
    part = data["rows"][data["rows"].group.isin(FOLDS[args.fold])]
    checked = []
    for rate, df in part.groupby("rate"):
        index = df.index[:1].tolist()
        x = data["x"][index].cuda().contiguous()
        cached = tuple(a[index].cuda() for a in (data["refs"]["native"], data["refs"][HISTORY], values))
        old = model.correct(x, int(rate), cached, archive.lookup(x))
        torch.cuda.synchronize()
        start = perf_counter()
        legal, packet = model.single_issue(x, int(rate))
        torch.cuda.synchronize()
        issued = perf_counter()
        current = model.correct(x, int(rate), legal, packet)
        torch.cuda.synchronize()
        finish = perf_counter()
        rms = (old-current).square().mean().sqrt().item()
        assert rms < 2e-4
        checked.append(dict(file=df.iloc[0].file, rate=int(rate), physical_rms_m_s=rms,
                            native_and_frozen_issue_ms=(issued-start)*1e3, correction_ms=(finish-issued)*1e3))
    out = ROOT / "online" / f"{args.role}_{args.arm}"
    out.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(checked).to_csv(out / "windows.csv", index=False)
    save_receipt(out, "receipt.json", code=sha_file(__file__), source=identity, observation_recipe=sha_file(prior),
                 weights=model.forecast_weights, native_stages=TIMES, new_native_denoises=len(checked)*4,
                 future_labels_read=0, new_confirmation_opened=0)
    print(pd.DataFrame(checked).to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--role", choices=("measured","mixed"), default="measured")
    parser.add_argument("--arm", choices=ARMS, default="response_signed")
    parser.add_argument("--fold", type=int, choices=(0,1,2), default=0)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--rate", choices=(1,2), type=int)
    a = parser.parse_args()
    if not a.audit and (a.input is None or a.output is None or a.rate is None or a.output.exists()):
        parser.error("Supply an input, its cadence, and an unused output path.")
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    model = ResponseIssuer(a.fold, a.role, a.arm)
    if a.audit:
        audit(model, a)
    else:
        data = np.load(a.input, allow_pickle=False)
        if data.shape != (2,20,32,64) or not np.isfinite(data).all():
            parser.error("Expected finite physical velocity of shape (2, 20, 32, 64).")
        known = torch.as_tensor(data, device="cuda", dtype=torch.float32).unsqueeze(0)
        result = model.correct(known, a.rate, *model.single_issue(known, a.rate))
        with a.output.open("xb") as fp:
            np.save(fp, result[0].numpy(), allow_pickle=False)
