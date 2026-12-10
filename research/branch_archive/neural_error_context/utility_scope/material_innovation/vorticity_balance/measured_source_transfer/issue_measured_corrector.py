"""Issue a frozen measured corrector from one 20-frame velocity observation."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from episode_data import Support
from fit_measured_scope import OUT, SEEDS
from fit_operator import predict, restore
from issue_history_response import PureHistory
from issue_prospective_band import Forecaster, TIMES
from issue_source_anchors import reference_batch
from local_context_operator import observed_features, query_features
from regime_data import HISTORY
from run_innovations import read_json
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
ARMS = {"expanded_signed": "solve_aligned", "expanded_blank": "solve_blank"}


class MeasuredCorrector:
    def __init__(self, fold, seed):
        self.forecaster = Forecaster()
        self.anchor = PureHistory(fold if fold < 3 else 0)
        self.support = Support()
        source = OUT / str(seed)
        receipt = read_json(source / "receipt.json")
        self.heads = {}
        self.weights = {}
        for arm in ARMS:
            key = f"{fold}/{arm}"
            fit = source / key
            assert sha_file(fit / "receipt.json") == receipt["fits"][key]
            self.heads[arm] = restore(fit, 480)
            self.weights[arm] = sha_file(fit / "step480.pt")

    @torch.no_grad()
    def read(self, x, rate, b, h, center, arm):
        a, e = observed_features(x, self.support)
        q, d = query_features(x, center, h, b, x.new_full((len(x),), rate))
        return predict(self.heads[arm], dict(c=center, features=(a, e, q, d)),
                       list(range(len(x))), ARMS[arm])

    @torch.no_grad()
    def __call__(self, x, rate, arm):
        shared, forecasts = self.forecaster(x, rate)
        engine = self.forecaster.spatial.engine
        assert engine.steps == TIMES and engine.reference.denoises == 4 * len(x)
        h = torch.stack([f["strict_full"] for f in forecasts.values()]).mean(0).to(x)
        b = shared["native"].to(x)
        upstream = shared["strong_state_history"].to(x)
        center = reference_batch(x, rate, b, h, upstream, [self.anchor])[0][:, 0].to(x)
        field = self.read(x, rate, b, h, center, arm)
        assert field.shape == x.shape and field.isfinite().all()
        return field, b.cpu(), center.cpu()


def audit(method):
    from measured_replay import STRONG, observations

    panels, source = observations()
    panel = panels["measured_expanded"]
    rows = []
    for rate, group in panel["rows"].groupby("rate"):
        ids = group.index[:1].tolist()
        x = panel["x"][ids].cuda().contiguous()
        b, h, center = (panel["refs"][k][ids].cuda() for k in ("native", HISTORY, STRONG))
        expected = method.read(x, int(rate), b, h, center, "expanded_signed")
        actual = method(x, int(rate), "expanded_signed")
        contrasts = dict(corrected=(actual[0], expected), native=(actual[1], b.cpu()),
                         strong_point=(actual[2], center.cpu()))
        for name, (fresh, cached) in contrasts.items():
            delta = fresh - cached
            rms = delta.square().mean().sqrt().item()
            assert rms < 2e-4, (name, rate, rms)
            rows.append(dict(arm=name, rate=int(rate), file=group.iloc[0].file, rms_m_s=rms,
                             max_abs_m_s=delta.abs().max().item()))
    dest = ROOT / "online_audit.csv"
    data = pd.DataFrame(rows)
    data.to_csv(dest, index=False)
    write(ROOT / "online_audit.json", dict(archive=source, weights=method.weights, fold=3, seed=42,
          code=sha_file(__file__), native_steps=TIMES, native_denoises=8,
          target_values_read=0, new_confirmation_opened=0, products={dest.name: sha_file(dest)}))
    print(data.to_string(index=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, help="Physical velocity NumPy array of shape (2,20,32,64)")
    p.add_argument("--output", type=Path, help="New .npy path for the corrected velocity in m/s")
    p.add_argument("--rate", type=int, choices=(1, 2), help="1 for 0.02 s, 2 for 0.04 s")
    p.add_argument("--fold", type=int, choices=range(4), default=3)
    p.add_argument("--seed", type=int, choices=SEEDS, default=42)
    p.add_argument("--arm", choices=ARMS, default="expanded_signed")
    p.add_argument("--audit", action="store_true")
    args = p.parse_args()
    if args.audit:
        if (args.fold, args.seed) != (3, 42) or args.input or args.output:
            p.error("Audit uses the fixed fold 3 and seed 42 on two archived observations")
    elif args.input is None or args.output is None or args.rate is None:
        p.error("Issuance requires --input, --output and --rate")
    elif args.output.exists():
        p.error("The output path already exists")
    configure()
    torch.set_num_threads(4)
    method = MeasuredCorrector(args.fold, args.seed)
    if args.audit:
        audit(method)
        return
    input_array = np.load(args.input, allow_pickle=False)
    if input_array.shape != (2, 20, 32, 64) or not np.isfinite(input_array).all():
        p.error("Expected a finite (2,20,32,64) physical velocity array")
    x = torch.as_tensor(input_array, dtype=torch.float32, device="cuda").unsqueeze(0)
    forecast, _, _ = method(x, args.rate, args.arm)
    with args.output.open("xb") as f:
        np.save(f, forecast[0].numpy(), allow_pickle=False)


if __name__ == "__main__":
    main()
