"""Issue matched condition secants of the strong, strictly observation-only point."""
import argparse
import inspect
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch

from acquire import fingerprint, save
from acquire_poitiers import CACHE, sha_file, write
from condition_issue import RECEIPT as TANGENT, directions, native_defaults
from issue_attention import Forecast
from kinematics_data import physical
from load_signal import source_provenance
from matched_modality import paths, validate
from ridge_data import FOLDS, fold_arrays
from run_innovations import read_json
from scale_screen import feature_views, frozen_center, restore
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
LOCK = ROOT / "definition.json"
RECEIPT = ROOT / "issue_receipt.json"
EPS = .005


class PureHistory:
    def __init__(self, fold):
        self.path = Forecast("zero_native", fold, 42)
        self.head = restore(42, fold, "zero_native", 320)
        self.fold = fold

    @torch.no_grad()
    def point(self, x, u, proxy, rate):
        r = torch.full((len(x),), rate, device=x.device)
        base = frozen_center(x, u, proxy, proxy, r, self.fold, 42, self.path.previous)
        return base + self.head(feature_views(x, u, proxy, proxy, r)["zero_native"])

    @torch.no_grad()
    def __call__(self, x, rate):
        upstream = physical(self.path.center(x)[0])
        proxy = torch.stack([m(x, rate) for m in self.path.strict]).mean(0)
        assert self.path.native is None and self.path.center.issue.native is None
        assert all(not m.source.spatial.engine.steps for m in self.path.strict)
        return torch.stack((self.point(x, upstream, proxy, rate), upstream))

    @torch.no_grad()
    def secant(self, x, rate, seed, step=EPS):
        out = (self(x + step*seed, rate) - self(x - step*seed, rate)) / (2*step)
        assert out.isfinite().all()
        return out


def cache_path():
    return CACHE / f"strong-history-condition-{sha_file(LOCK)[:20]}.pt"


def lock(observed):
    proof = dict(code=sha_file(Path(__file__)), protocol=sha_file(ROOT / "PROTOCOL.md"),
                 observations=sha_file(observed), native_receipt=sha_file(TANGENT), source=source_provenance(),
                 issue_history=sha_file(Path(inspect.getfile(Forecast))), readout=sha_file(Path(inspect.getfile(frozen_center))),
                 folds=[list(keys) for keys in FOLDS], epsilon=EPS, targets_read=0)
    if LOCK.exists():
        assert read_json(LOCK) == proof
    else:
        write(LOCK, proof)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    configure()
    native_defaults()
    torch.set_num_threads(4)
    observed, _ = paths()
    validate(observed)
    lock(observed)
    packet = torch.load(observed, map_location="cpu", weights_only=False)
    ids = packet["rows"]
    data, timing, stability = {}, [], []
    forward_windows = 0
    for fold, groups in enumerate(FOLDS if not args.smoke else FOLDS[:1]):
        _, index = fold_arrays(ids, groups)
        engine = PureHistory(fold)
        for rate in (1, 2):
            at_rate = [j for j in index if ids[j]["rate"] == rate]
            blocks = [at_rate[:1]] if args.smoke else [at_rate[j:j+4] for j in range(0,len(at_rate),4)]
            for i, ix in enumerate(blocks):
                x = packet["x"][ix].cuda().contiguous()
                perturbation = directions(x, engine.path.helper)["aligned"]
                expected = packet["shared"]["strong_state_history"][ix].cuda()
                proxy = torch.stack([item["strict_full"][ix] for item in packet["pred"].values()]).mean(0).cuda()
                h0 = torch.stack((engine.point(x, expected, proxy, rate), expected))
                start = perf_counter()
                h = engine(x, rate)
                t = engine.secant(x, rate, perturbation)
                torch.cuda.synchronize()
                forward_windows += 3 * len(ix)
                baseline_rmse = (h-h0).square().flatten(2).mean(2).sqrt().max().item()
                assert baseline_rmse < 8e-5, baseline_rmse
                timing.append(dict(fold=fold, rate=rate, first_row=ix[0], windows=len(ix), rms=baseline_rmse,
                                   block_ms=(perf_counter()-start)*1000, history_passes=3*len(ix), native_denoises=0))
                for k, j in enumerate(ix):
                    data[j] = t[:, k].cpu().contiguous()
                if i == 0:
                    for scale in (.5, 2.):
                        z = engine.secant(x[:1], rate, perturbation[:1], EPS*scale)
                        forward_windows += 2
                        for j, name in enumerate(("strong_history","upstream_history")):
                            main_signal = t[j, :1]
                            rms = main_signal.square().mean().sqrt()
                            relative = (z[j]-main_signal).norm()/main_signal.norm().clamp_min(1e-10)
                            cosine = torch.nn.functional.cosine_similarity(main_signal.flatten(),z[j].flatten(),dim=0)
                            stability.append(dict(fold=fold, rate=rate, row=ix[0], arm=name, step=EPS*scale,
                                                  reference_rms=float(rms), relative_l2=float(relative), cosine=float(cosine)))
            print("history", fold, rate, len(at_rate) if not args.smoke else 1, "issued", flush=True)
    tag = "smoke" if args.smoke else "issue"
    pd.DataFrame(timing).to_csv(ROOT / f"{tag}_timing.csv", index=False)
    pd.DataFrame(stability).to_csv(ROOT / f"{tag}_steps.csv", index=False)
    artifact = None
    if not args.smoke:
        assert set(data)==set(range(64))
        output = torch.stack([data[j] for j in range(len(data))]).transpose(0,1).contiguous()
        artifact = cache_path()
        save(dict(strong_history=output[0], upstream_history=output[1], rows=ids,
                  observations=[fingerprint(o) for o in packet["x"]]), artifact)
    write(ROOT / f"{tag}_receipt.json", dict(lock=sha_file(LOCK), tensor=sha_file(artifact) if artifact else None,
            windows=len(data), history_passes=forward_windows, native_denoises=0, future_targets=0,
            products={k.name:sha_file(k) for k in ROOT.glob(f"{tag}_*.csv")}))
    print("history issue passes", forward_windows, flush=True)


def load_responses():
    q = read_json(RECEIPT)
    p = cache_path()
    assert q["lock"] == sha_file(LOCK) and q["tensor"] == sha_file(p)
    assert q["future_targets"] == q["native_denoises"] == 0
    return torch.load(p, map_location="cpu", weights_only=False)


if __name__ == "__main__":
    main()
