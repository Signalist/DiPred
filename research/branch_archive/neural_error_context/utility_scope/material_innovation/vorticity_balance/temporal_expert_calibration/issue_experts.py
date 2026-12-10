"""Issue three temporal experts after a single frozen DiPred trajectory."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from episode_data import Support
import extend_mixed_budget as budget
from fit_crossfit_experts import NAMES, OUT as CROSSFIT, SEEDS
from fit_operator import restore
from issue_observed_coordinates import base
from issue_prospective_band import Forecaster
from issue_training_windows import previous
from local_context_operator import observed_features, query_features
from match_ensemble_variance import OUT as ENSEMBLE
from ridge_data import FOLDS
from run_innovations import read_json
from train_prefix import configure

ROOT = Path(__file__).resolve().parent


class TemporalExperts:
    def __init__(self, seed, fold):
        self.helper = Support()
        record = read_json(ENSEMBLE / "receipt.json")
        members = {}
        self.weights = {}
        for name in NAMES:
            p = budget.ROOT / f"budget_seed{seed}"
            if name == "middle_signed":
                p = CROSSFIT / "42" / "outer" if seed == 42 else ENSEMBLE / "additional" / str(seed)
            model = p / str(fold) / name
            key = f"{seed}/{fold}/{name}"
            assert sha_file(model / "receipt.json") == record["updated_models"].get(key, record["reused_models"].get(key))
            self.weights[name] = sha_file(model / "step960.pt")
            members[name] = restore(model, 960)
        self.members = members

    @torch.inference_mode()
    def __call__(self, x, v, h, b, rate):
        if x.shape != (1, 2, 20, 32, 64) or rate not in (1, 2) or not x.isfinite().all():
            raise ValueError("expected one finite 20-frame observation at a registered cadence")
        seconds = torch.full((1,), rate, device=x.device, dtype=torch.long)
        p, e = observed_features(x, self.helper)
        q, z = query_features(x, v, h, b, seconds)
        outputs = [v + head(p, e, q, z, "solve_aligned")[0] for head in self.members.values()]
        return torch.stack(outputs).mean(dim=0).cpu()


def audit():
    packet, evidence = previous()
    assert evidence["target"] is None and "y" not in packet
    heads = TemporalExperts(42, 0)
    backbone = Forecaster()
    records = []
    for rate in (1, 2):
        row = next(i for i, r in enumerate(packet["rows"]) if r["rate"] == rate and r["group"] in FOLDS[0])
        index = slice(row, row+1)
        x = packet["x"][index].cuda().contiguous()
        known = tuple(torch.stack([packet["predictions"][str(s)][k][index] for s in SEEDS]).mean(0).cuda()
                      for k in ("full", "strict_full"))
        known += (packet["shared"]["native"][index].cuda(),)
        torch.cuda.synchronize()
        start = perf_counter()
        live, steps = base(backbone, x, rate)
        torch.cuda.synchronize()
        native_time = (perf_counter() - start) * 1000
        start = perf_counter()
        y = heads(x, *live, rate)
        torch.cuda.synchronize()
        elapsed = (perf_counter() - start) * 1000
        rms = (y - heads(x, *known, rate)).square().mean().sqrt().item()
        assert y.shape == x.shape and rms < 1e-4 and steps == 4
        records.append(dict(file=packet["rows"][row]["file"], rate=rate, readout_count=len(heads.members),
                            forecast_rms_m_s=rms, native_calls=steps, primary_ms=native_time, three_readout_ms=elapsed))
    frame = pd.DataFrame(records)
    file = ROOT / "expert_online.csv"
    frame.to_csv(file, index=False)
    print(frame.to_string(index=False), flush=True)
    write(ROOT / "expert_online_receipt.json", dict(code=sha_file(__file__), cache=evidence, weights=heads.weights,
          target_values_read=0, new_native_denoises=int(frame.native_calls.sum()), new_confirmation_opened=0,
          products={file.name: sha_file(file)}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("observed", type=Path, nargs="?")
    p.add_argument("forecast", type=Path, nargs="?")
    p.add_argument("--seed", choices=SEEDS, type=int, default=42)
    p.add_argument("--fold", choices=range(len(FOLDS)), type=int, default=0)
    p.add_argument("--rate", choices=(1, 2), type=int, default=2)
    p.add_argument("--audit", action="store_true")
    args = p.parse_args()
    configure()
    if args.audit:
        audit()
        return
    if args.observed is None or args.forecast is None:
        p.error("provide input and output NumPy paths")
    values = np.load(args.observed, allow_pickle=False)
    if values.shape != (2, 20, 32, 64) or not np.isfinite(values).all():
        p.error("expected [2,20,32,64] physical velocities")
    x = torch.as_tensor(values[None].copy(), device="cuda", dtype=torch.float32)
    model = TemporalExperts(args.seed, args.fold)
    fields, _ = base(Forecaster(), x, args.rate)
    pred = model(x, *fields, args.rate)
    with args.forecast.open("xb") as file:
        np.save(file, pred[0].numpy(), allow_pickle=False)


if __name__ == "__main__":
    main()
