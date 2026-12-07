"""Reproduce the measured roughness readout from one real observed 20-frame window."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from condition_issue import Native, STEPS as NATIVE_STEPS, directions, native_defaults, native_map
from fit_roughness import OUT as SINGLE, ROOT, STEPS, restore
from issue_centres import load_centres, means, observed
from issue_history_response import PureHistory
from kinematics_data import physical
from ridge_data import FOLDS, fold_arrays
from roughness_model import ARMS, features, mapped
from run_innovations import read_json
from train_prefix import configure


class Issue:
    def __init__(self, arm, fold, folder):
        assert arm in ARMS and 0 <= fold < len(FOLDS)
        self.arm = arm
        self.pure = PureHistory(fold)
        self.native = None if arm == "strict_history" else Native()
        self.steps = []
        if self.native is not None:
            self.native.net.net.register_forward_pre_hook(lambda _, a: self.steps.append(int(a[1][0])))
        name = f"{fold}/{arm}"
        proof = read_json(folder / "receipt.json")
        assert sha_file(folder / name / "receipt.json") == proof["fits"][name]
        self.head = restore(folder / name, STEPS[-1])

    def decode(self, x, base, pure, query, rate):
        r = torch.full((len(x),), rate, device=x.device)
        f = mapped(features(x, base, pure, query, r), self.arm)
        return base + self.head(*f)[0]

    @torch.no_grad()
    def __call__(self, x, rate):
        assert x.shape == (1, 2, 20, 32, 64) and x.isfinite().all() and rate in (1, 2)
        native_defaults()
        torch.cuda.synchronize()
        t = perf_counter()
        u = physical(self.pure.path.center(x)[0])
        proxy = torch.stack([m(x, rate) for m in self.pure.path.strict]).mean(0)
        h = self.pure.point(x, u, proxy, rate)
        perturbation = directions(x, self.pure.path.helper)["aligned"]
        response = self.pure.secant(x, rate, perturbation)
        self.steps.clear()
        if self.native is None:
            b = proxy
        else:
            cond = (x - self.native.mean) / self.native.std
            b = native_map(self.native, cond, torch.zeros_like(cond))
            assert self.steps == list(NATIVE_STEPS) == [99, 66, 33, 0]
        d, d0 = means((x, b, [{"rate": rate}]), h, proxy, u, response, self.pure.fold, self.pure.path.helper)
        pure = h + d0
        base = pure if self.native is None else h + d
        query = u if self.arm in ("history_query", "strict_history") else b
        p = self.decode(x, base, pure, query, rate)
        torch.cuda.synchronize()
        return p, base, 1000 * (perf_counter() - t)


def audit(root):
    obs, p = observed("measured")
    s = load_centres("measured")
    assert obs["rows"] == s["rows"]
    _, indices = fold_arrays(obs["rows"], FOLDS[0])
    logs = []
    for a in ("aligned", "strict_history"):
        issuer = Issue(a, 0, root)
        for rate in (1, 2):
            j = next(i for i in indices if obs["rows"][i]["rate"] == rate)
            z = slice(j, j + 1)
            x = obs["x"][z].cuda().contiguous()
            h = s["anchor"][z].cuda()
            pure = h + s["mean_history"][z].cuda()
            b = obs["shared"]["native"][z].cuda()
            u = obs["shared"]["strong_state_history"][z].cuda()
            base = h + s["mean_native"][z].cuda() if a == "aligned" else pure
            with torch.no_grad():
                expected = issuer.decode(x, base, pure, b if a == "aligned" else u, rate)
            point, issued_base, elapsed = issuer(x, rate)
            rms = (point - expected).square().mean().sqrt().item()
            drift = (base - issued_base).square().mean().sqrt().item()
            assert max(rms, drift) < .00015
            logs.append(dict(arm=a, file=obs["rows"][j]["file"], rate=rate, steps=len(issuer.steps),
                             elapsed_ms=elapsed, forecast_rms_m_s=rms, base_rms_m_s=drift))
    table = pd.DataFrame(logs)
    assert table.steps.tolist() == [4, 4, 0, 0]
    path = ROOT / "online.csv"
    table.to_csv(path, index=False)
    write(ROOT / "online.json", dict(code=sha_file(__file__), observed=sha_file(p), weights=sha_file(root / "receipt.json"),
          reads_future=0, new_native_denoises=int(table.steps.sum()), products={path.name: sha_file(path)}))
    print(table.to_string(index=False), flush=True)


def main():
    configure()
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observed", type=Path, nargs="?")
    parser.add_argument("forecast", type=Path, nargs="?")
    parser.add_argument("--rate", type=int, choices=(1, 2), default=1)
    parser.add_argument("--fold", type=int, choices=range(len(FOLDS)), default=0)
    parser.add_argument("--arm", choices=ARMS, default="aligned")
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--weights", type=Path, default=SINGLE / "42")
    args = parser.parse_args()
    if args.audit:
        audit(args.weights)
    else:
        if args.observed is None or args.forecast is None:
            parser.error("Provide observed and forecast .npy paths")
        x = torch.as_tensor(np.load(args.observed, allow_pickle=False), dtype=torch.float32, device="cuda")
        if x.ndim == 4:
            x = x.unsqueeze(0)
        q = Issue(args.arm, args.fold, args.weights)(x.contiguous(), args.rate)[0]
        np.save(args.forecast, q.cpu().numpy(), allow_pickle=False)


if __name__ == "__main__":
    main()
