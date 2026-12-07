"""Issue an archived grouped residual from one measured history and one optional DiPred call."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from cadence_data import Context, Native, device
from fit_grouped import FOLDS, OUT as PILOT, ROOT, STEPS, restore
from measured_free_transfer import OUT as MEASURED, PACK, paths
from replicate_grouped import ARMS, OUT as REPLICATED, SEEDS
from run_innovations import read_json


class Issue:
    def __init__(self, arm, fold, seed=42):
        assert arm in ARMS and 0 <= fold < len(FOLDS)
        assert seed in (42, *SEEDS)
        self.arm = arm
        self.history = Context(history_only=True)
        self.backbone = Native() if arm.endswith("_native") else None
        source, key = (PILOT, f"{fold}/{arm}") if seed == 42 else (REPLICATED, f"{seed}/{fold}/{arm}")
        folder = source / key
        assert sha_file(folder / "receipt.json") == read_json(source / "receipt.json")["fits"][key]
        self.head = restore(folder, STEPS[-1])

    @torch.inference_mode()
    def __call__(self, x, rate):
        assert x.shape == (1, 2, 20, 32, 64) and x.isfinite().all() and rate in (1, 2)
        x = x.contiguous()
        torch.cuda.synchronize()
        start = perf_counter()
        base = self.history(x, x, x, benchmarks=False)[0]["center"]
        steps = []
        native = None
        if self.backbone is not None:
            def observe(_module, args):
                steps.append(int(args[1][0]))

            handle = self.backbone.net.net.register_forward_pre_hook(observe)
            try:
                native = self.backbone(x)
            finally:
                handle.remove()
            assert steps == [99, 66, 33, 0]
        clock = torch.tensor([rate], device=x.device)
        d, _ = self.head(x, base, native, clock, self.arm)
        torch.cuda.synchronize()
        return base + d, base, native, steps, 1000 * (perf_counter() - start)


def audit():
    observed, _, _, _ = paths()
    source = torch.load(observed, map_location="cpu", weights_only=False)
    assert sha_file(PACK) == read_json(MEASURED / "issue.json")["tensor"]
    archived = torch.load(PACK, map_location="cpu", weights_only=False)
    assert source["rows"] == archived["rows"]
    rows = pd.DataFrame(source["rows"])
    held = rows[rows.group.astype(str).isin(FOLDS[0])].drop_duplicates("rate")
    reports = []
    for arm in ARMS:
        model = Issue(arm, fold=0)
        for j, row in held.iterrows():
            x = source["x"][j:j + 1].cuda()
            cached_history = archived["refs"]["history_point"][j:j + 1].cuda()
            cached_native = archived["refs"]["native"][j:j + 1].cuda() if arm.endswith("_native") else None
            with torch.inference_mode():
                d, _ = model.head(x, cached_history, cached_native, torch.tensor([row.rate], device=x.device), arm)
                expected = cached_history + d
            issued, h, b, steps, duration = model(x, int(row.rate))
            history_gap = (h - cached_history).square().mean().sqrt().item()
            native_gap = (b - cached_native).square().mean().sqrt().item() if b is not None else None
            gap = (issued - expected).square().mean().sqrt().item()
            assert gap < .0002 and history_gap < .0002 and (native_gap is None or native_gap < .0002)
            reports.append(dict(arm=arm, file=row.file, rate=row.rate, fold=0, denoises=len(steps),
                                elapsed_ms=duration, history_rms_m_s=history_gap, native_rms_m_s=native_gap,
                                forecast_rms_m_s=gap))
    q = pd.DataFrame(reports)
    assert q.denoises.tolist() == [4, 4, 0, 0]
    path = ROOT / "grouped_online.csv"
    q.to_csv(path, index=False)
    write(ROOT / "grouped_online.json", dict(code=sha_file(__file__), pilot=sha_file(PILOT / "receipt.json"),
          observed=sha_file(MEASURED / "issue.json"), new_native_denoises=int(q.denoises.sum()),
          future_target_reads=0, products={path.name: sha_file(path)}))
    print(q.to_string(index=False), flush=True)


def main():
    device()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("observed", type=Path, nargs="?")
    p.add_argument("forecast", type=Path, nargs="?")
    p.add_argument("--audit", action="store_true")
    p.add_argument("--arm", choices=ARMS, default="local_native")
    p.add_argument("--fold", type=int, choices=range(len(FOLDS)), default=0)
    p.add_argument("--rate", type=int, choices=(1, 2), default=1)
    p.add_argument("--seed", type=int, choices=(42, *SEEDS), default=42)
    args = p.parse_args()
    if args.audit:
        audit()
    else:
        if args.observed is None or args.forecast is None:
            p.error("Provide both observed and forecast .npy paths")
        x = torch.from_numpy(np.load(args.observed, allow_pickle=False)).float().cuda()
        if x.ndim == 4:
            x = x.unsqueeze(0)
        prediction = Issue(args.arm, args.fold, args.seed)(x, args.rate)[0]
        np.save(args.forecast, prediction.cpu().numpy())


if __name__ == "__main__":
    main()
