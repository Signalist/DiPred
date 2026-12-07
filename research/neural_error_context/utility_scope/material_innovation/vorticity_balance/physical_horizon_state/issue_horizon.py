"""Run one frozen DiPred trajectory and a selected 20-frame residual head from observed velocities."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
import fit_operator
from fit_horizon_state import OUT as FIT, ROOT, fixed_forecast, predict, restore
from fit_initial_seed import prediction as seed_prediction
from fit_innovation_state import OUT as INNOVATION, predict as predict_innovation, restore as restore_innovation
from fit_measured_scope import format_inputs
from horizon_state import MODES, features
from initial_seed import features as seed_features
from innovation_state import features as innovation_features
from issue_initial_state import Issuer
from issue_prospective_band import TIMES
from local_context_operator import CUTS, SCALE, observed_features, pool, query_features
from measured_replay import STRONG, observations
from regime_data import HISTORY
from run_innovations import read_json
from train_prefix import configure

ARMS = (*MODES, "integrate_signed", "parallel_signed", "seed_only")


class HorizonIssuer(Issuer):
    def __init__(self, fold, modes):
        super().__init__(fold)
        self.forecast_weights = {name: self.weights[name] for name in ("motion", "seed_signed")}
        self.readouts = {}
        for mode in modes:
            if mode == "seed_only":
                continue
            tag = f"{fold}/{mode}"
            root, read = (FIT / "42", restore) if mode in MODES else (INNOVATION, restore_innovation)
            assert sha_file(root / tag / "receipt.json") == read_json(root / "receipt.json")["fits"][tag]
            self.readouts[mode] = read(root / tag, 480)
            self.forecast_weights[mode] = sha_file(root / tag / "step480.pt")

    @torch.inference_mode()
    def prepare(self, observed, rates, b, h, c):
        a, e = observed_features(observed, self.helper)
        q, driver = query_features(observed, c, h, b, rates)
        obs_motion = pool(torch.cat([observed[:, :, t:t+4] - observed[:, :, t-1:t+3] for t in CUTS], dim=2)) / SCALE
        matched = obs_motion * (e.square().mean(dim=2, keepdim=True).sqrt() /
                                obs_motion.square().mean(dim=2, keepdim=True).sqrt().clamp_min(1e-8))
        info = dict(c=c, refs={"native": b, HISTORY: h}, features=(a, e, q, driver), motion=matched)
        direct = fit_operator.predict(self.direct, format_inputs(info, "motion"),
                                      list(range(len(observed))), "solve_aligned").cuda()
        first_data = seed_features(info, observed, direct, 27890 + self.fold)
        seed = seed_prediction(self.heads["seed_signed"], first_data, "seed_signed").cuda()
        return info, direct, seed

    @torch.inference_mode()
    def read(self, x, rate, b, h, c, arms):
        rates = x.new_full((len(x),), rate)
        info, direct, seed = self.prepare(x, rates, b, h, c)
        point = fixed_forecast(direct, seed).cpu()
        output = {}
        for arm in arms:
            if arm == "seed_only":
                output[arm] = point
                continue
            model = self.readouts[arm]
            if arm in MODES:
                delta = predict(model, features(info, x, seed, direct, rates), arm)
            else:
                delta = predict_innovation(model, innovation_features(info, x, seed, direct, rates, 5344 + self.fold), arm)
            result = point + delta
            assert torch.equal(result[:, :, 0], point[:, :, 0]) and result.shape == x.shape
            assert result.isfinite().all()
            output[arm] = result
        return output


def audit(issuer, modes):
    p, source = observations()
    panel = p["measured_expanded"]
    rows = []
    for rate, group in panel["rows"].groupby("rate"):
        rt = int(rate)
        rows_idx = group.index[:1].tolist()
        x = panel["x"][rows_idx].cuda().contiguous()
        stored = tuple(panel["refs"][k][rows_idx].cuda() for k in ("native", HISTORY, STRONG))
        expected = issuer.read(x, rt, *stored, modes)
        torch.cuda.synchronize()
        begin = perf_counter()
        actual = issuer.forecasts(x, rt)
        torch.cuda.synchronize()
        upstream = (perf_counter() - begin) * 1000
        for arm in modes:
            begin = perf_counter()
            forecast = issuer.read(x, rt, *actual, (arm,))[arm]
            torch.cuda.synchronize()
            elapsed = (perf_counter() - begin) * 1000
            rms = (forecast - expected[arm]).square().mean().sqrt().item()
            assert rms < 2e-4, (arm, rate, rms)
            rows.append(dict(file=group.iloc[0].file, rate=rt, arm=arm, rms_m_s=rms,
                             upstream_ms=upstream, readout_ms=elapsed))
    out = ROOT / "online"
    out.mkdir(exist_ok=True)
    f = out / "real_window.csv"
    table = pd.DataFrame(rows)
    table.to_csv(f, index=False)
    write(out / "receipt.json", dict(code=sha_file(__file__), observations=source, weights=issuer.forecast_weights,
          fold=issuer.fold, native_steps=TIMES, native_denoises=8, target_values_read=0,
          new_confirmation_opened=0, products={f.name: sha_file(f)}))
    print(table.round(8).to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--rate", type=int, choices=(1, 2))
    parser.add_argument("--fold", type=int, choices=range(4), default=3)
    parser.add_argument("--arm", choices=ARMS, default="physical_seed")
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    configure()
    torch.set_num_threads(4)
    if args.audit:
        if args.input or args.output or args.fold != 3:
            parser.error("Audit uses the fourth fold and two saved inputs")
        modes = ("seed_only", "physical_seed", "index_seed", "integrate_signed", "parallel_signed")
        audit(HorizonIssuer(args.fold, modes), modes)
        return
    if args.input is None or args.rate is None or args.output is None or args.output.exists():
        parser.error("Provide a real observation array, sampling interval and a new output path")
    observed = np.load(args.input, allow_pickle=False)
    if observed.shape != (2, 20, 32, 64) or not np.isfinite(observed).all():
        parser.error("Expected finite (2,20,32,64) observed velocities in m/s")
    x = torch.as_tensor(observed, dtype=torch.float32, device="cuda").unsqueeze(0)
    issuer = HorizonIssuer(args.fold, (args.arm,))
    frame = issuer.read(x, args.rate, *issuer.forecasts(x, args.rate), (args.arm,))[args.arm]
    with args.output.open("xb") as stream:
        np.save(stream, frame[0].numpy(), allow_pickle=False)


if __name__ == "__main__":
    main()
