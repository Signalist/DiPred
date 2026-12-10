"""Run an expanded-source corrector on one raw 20-frame observation."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from episode_data import Support
from fit_expanded_anchor import fit_reader
from fit_identified_transition import OUT as TRANSITION, restore as transition_reader
from fit_larger_sources import OUT as LARGER
from fit_operator import restore as direct_reader
from fit_reference_space import OUT as REFERENCE, prepared, restore as reference_reader
from fit_temporal_coverage import OUT as TEMPORAL
from issue_observed_coordinates import base
from issue_prospective_band import Forecaster
from issue_training_windows import previous
from local_context_operator import observed_features, query_features
from native_components_history import SEEDS
from ridge_data import FOLDS
from run_innovations import read_json
from train_prefix import configure
from train_expanded_controls import ROOT


MODES = {
    "mixed": (TEMPORAL, "mixed_signed", direct_reader),
    "identified": (TRANSITION, "recurrent", transition_reader),
    "reference": (REFERENCE, "full_signed", reference_reader),
}
CHECKPOINT = 480


class Corrector:
    def __init__(self, method, seed, fold):
        self.method = method
        root, self.arm, restore = MODES[method]
        parent = root / str(seed)
        location = f"{fold}/{self.arm}"
        top = parent / "receipt.json"
        fit = parent / location / "receipt.json"
        assert sha_file(fit) == read_json(top)["fits"][location]
        self.model = restore(fit.parent, CHECKPOINT)
        self.identity = {"experiment": sha_file(top), "fit": sha_file(fit),
                         "checkpoint": sha_file(fit.parent / f"step{CHECKPOINT}.pt")}
        self.support = Support()
        if method != "mixed":
            direct = LARGER / str(seed)
            self.direct = fit_reader(direct, fold)
            self.identity["direct"] = sha_file(direct / str(fold) / "expanded_blank" / f"step{CHECKPOINT}.pt")

    @torch.inference_mode()
    def __call__(self, x, v, h, b, rate):
        if x.shape != (1, 2, 20, 32, 64) or rate not in (1, 2) or not x.isfinite().all():
            raise ValueError("expected finite [1,2,20,32,64] observed velocities and a registered cadence")
        clock = x.new_full((1,), rate, dtype=torch.long)
        features = (*observed_features(x, self.support), *query_features(x, v, h, b, clock))
        if self.method == "mixed":
            delta, _ = self.model(*features, "solve_aligned")
            return (v + delta).cpu()
        direct, _ = self.direct(*features, "solve_blank")
        anchor = v + direct
        if self.method == "identified":
            delta, _, _ = self.model(*features, self.arm)
        else:
            data = {"c": v, "features": features, "rows": pd.DataFrame({"rate": [rate]})}
            delta, _, _ = self.model(*prepared(data, anchor, h), self.arm)
        return (anchor + delta).cpu()


def audit(methods):
    packet, evidence = previous()
    assert evidence["target"] is None and "y" not in packet
    engine = Forecaster()
    correctors = {mode: Corrector(mode, 42, 0) for mode in methods}
    records = []
    for rate in (1, 2):
        index = next(i for i, row in enumerate(packet["rows"]) if row["rate"] == rate and row["group"] in FOLDS[0])
        use = slice(index, index + 1)
        x = packet["x"][use].cuda().contiguous()
        archive = tuple(torch.stack([packet["predictions"][str(s)][key][use] for s in SEEDS]).mean(0).cuda()
                        for key in ("full", "strict_full"))
        archive += (packet["shared"]["native"][use].cuda(),)
        torch.cuda.synchronize()
        start = perf_counter()
        live, steps = base(engine, x, rate)
        torch.cuda.synchronize()
        issue_ms = (perf_counter() - start) * 1000
        assert steps == 4
        for method, corrector in correctors.items():
            expected = corrector(x, *archive, rate)
            torch.cuda.synchronize()
            start = perf_counter()
            issued = corrector(x, *live, rate)
            torch.cuda.synchronize()
            head_ms = (perf_counter() - start) * 1000
            difference = (expected - issued).square().mean().sqrt().item()
            assert difference < 0.0001 and issued.shape == x.shape
            row = packet["rows"][index]
            records.append(dict(method=method, rate=rate, file=row["file"], boundary=row["boundary"],
                                cached_live_rms_m_s=difference, head_ms=head_ms, shared_issue_ms=issue_ms,
                                native_denoises_per_window=steps))
    result = pd.DataFrame(records)
    path = ROOT / "inference_audit.csv"
    result.to_csv(path, index=False)
    calls = result[["file", "boundary", "rate", "native_denoises_per_window"]].drop_duplicates()
    write(ROOT / "inference_audit.json", dict(code=sha_file(__file__), cache=evidence, target_values_read=0,
          new_native_denoises=int(calls.native_denoises_per_window.sum()), new_confirmation_opened=0,
          fits={k: v.identity for k, v in correctors.items()}, shared_trajectory=True,
          products={path.name: sha_file(path)}))
    print(result.to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observed", nargs="?", type=Path)
    parser.add_argument("forecast", nargs="?", type=Path)
    parser.add_argument("--mode", choices=MODES, default="mixed")
    parser.add_argument("--seed", type=int, choices=SEEDS, default=42)
    parser.add_argument("--fold", type=int, choices=range(len(FOLDS)), default=0)
    parser.add_argument("--rate", type=int, choices=(1, 2), default=2)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    configure()
    if args.audit:
        audit(MODES)
        return
    if args.observed is None or args.forecast is None:
        parser.error("provide observed and forecast .npy paths")
    data = np.load(args.observed, allow_pickle=False)
    if data.shape != (2, 20, 32, 64) or not np.isfinite(data).all():
        parser.error("expected finite [2,20,32,64] physical velocities")
    x = torch.as_tensor(data[None].copy(), dtype=torch.float32, device="cuda")
    model = Corrector(args.mode, args.seed, args.fold)
    values, _ = base(Forecaster(), x, args.rate)
    y = model(x, *values, args.rate)
    with args.forecast.open("xb") as handle:
        np.save(handle, y[0].numpy(), allow_pickle=False)


if __name__ == "__main__":
    main()
