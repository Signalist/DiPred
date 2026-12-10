"""Run the matched strict-history mixed-origin refit without a DiPred denoiser."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from build_issue import aux_full, short_forecasts
from episode_data import Support
from fit_mixed_native import OUT
from fit_operator import restore
from issue_capacity_support import StrictHistory
from issue_training_windows import previous
from local_context_operator import observed_features, query_features
from native_components_history import SEEDS
from ridge_data import FOLDS
from run_innovations import read_json
from strict_motion_band import FrozenHistory, restore as restore_history
from train_prefix import configure

ROOT = Path(__file__).resolve().parent


class HistoryForecast:
    def __init__(self, seed, fold):
        self.helper = Support()
        self.releases = [(StrictHistory(s), FrozenHistory(s), restore_history(s)) for s in SEEDS]
        target = OUT / str(seed)
        arm = f"{fold}/mixed_strict_signed"
        location = target / arm
        assert sha_file(location / "receipt.json") == read_json(target / "receipt.json")["fits"][arm]
        self.network = restore(location, 480)
        self.weights = sha_file(location / "step480.pt")

    @torch.no_grad()
    def baseline(self, x, rate):
        clock = x.new_full((len(x),), rate)
        past = short_forecasts(x, self.helper).cuda()
        auxiliary = aux_full(x, self.helper).cuda()
        points = []
        for history, features, project in self.releases:
            with torch.enable_grad():
                point = history(x, rate)
            assert history.spatial.engine.steps == []
            points.append(project(*features.fields(x, point, auxiliary, clock, past), "full")[0])
        return torch.stack(points).mean(0)

    @torch.inference_mode()
    def readout(self, x, history, rate):
        last = x[:, :, -1:].expand_as(x)
        r = x.new_full((len(x),), rate, dtype=torch.long)
        a, e = observed_features(x, self.helper)
        q, direct = query_features(x, history, last, last, r)
        assert not direct[:, 8:10].any()
        increment, _ = self.network(a, e, q, direct, "solve_aligned")
        return (history + increment).cpu()

    def __call__(self, x, rate):
        return self.readout(x, self.baseline(x, rate), rate)


def audit():
    forecaster = HistoryForecast(42, 0)
    packet, data = previous()
    assert data["target"] is None and "y" not in packet
    records = []
    for rate in (1, 2):
        i = next(j for j, row in enumerate(packet["rows"]) if row["rate"] == rate and row["group"] in FOLDS[0])
        x = packet["x"][i:i + 1].cuda().contiguous()
        original = torch.stack([packet["predictions"][str(s)]["strict_full"][i:i + 1] for s in SEEDS]).mean(0).cuda()
        torch.cuda.synchronize()
        start = perf_counter()
        live = forecaster.baseline(x, rate)
        forecast = forecaster.readout(x, live, rate)
        torch.cuda.synchronize()
        elapsed = (perf_counter() - start) * 1000
        expected = forecaster.readout(x, original, rate)
        error = (forecast - expected).square().mean().sqrt().item()
        release = (live - original).square().mean().sqrt().item()
        assert error < .0001 and release < .0001
        records.append(dict(file=packet["rows"][i]["file"], rate=rate, native_denoises=0, latency_ms=elapsed,
                            old_history_rms_m_s=release, full_forecast_rms_m_s=error))
    path = ROOT / "strict_online.csv"
    table = pd.DataFrame(records)
    table.to_csv(path, index=False)
    print(table.to_string(index=False), flush=True)
    write(ROOT / "strict_online_receipt.json", dict(code=sha_file(__file__), data=data, weights=forecaster.weights,
          target_values_read=0, new_native_denoises=0, new_confirmation_opened=0,
          products={path.name: sha_file(path)}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("observed", nargs="?", type=Path)
    p.add_argument("forecast", nargs="?", type=Path)
    p.add_argument("--rate", type=int, choices=(1, 2), default=2)
    p.add_argument("--seed", type=int, choices=SEEDS, default=42)
    p.add_argument("--fold", type=int, choices=range(len(FOLDS)), default=0)
    p.add_argument("--audit", action="store_true")
    args = p.parse_args()
    configure()
    if args.audit:
        audit()
        return
    if args.observed is None or args.forecast is None:
        p.error("provide observed and output NumPy paths")
    array = np.load(args.observed, allow_pickle=False)
    if array.shape != (2, 20, 32, 64) or not np.isfinite(array).all():
        p.error("expected finite [2,20,32,64] observed velocities")
    x = torch.as_tensor(array[None].copy(), device="cuda", dtype=torch.float32)
    y = HistoryForecast(args.seed, args.fold)(x, args.rate)
    with args.forecast.open("xb") as sink:
        np.save(sink, y[0].numpy(), allow_pickle=False)


if __name__ == "__main__":
    main()
