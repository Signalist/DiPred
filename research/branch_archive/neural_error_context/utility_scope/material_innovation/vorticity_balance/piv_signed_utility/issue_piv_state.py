"""Issue an archived dense signed residual from a real measured 20-frame observation."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from condition_issue import Native, directions, native_defaults, native_map
from episode_data import Support
from fit_signed_state import OUT as MODELS, ROOT, STEPS, load_head
from issue_centres import load_centres, means, observed
from issue_history_response import PureHistory
from kinematics_data import physical
from ridge_data import FOLDS, fold_arrays
from run_innovations import read_json
from signed_state_model import ARMS, prepare
from train_prefix import configure
from utility_data import backtest


class Issue:
    def __init__(self, arm, fold):
        assert arm in ARMS and 0 <= fold < len(FOLDS)
        self.arm = arm
        self.pure = PureHistory(fold)
        self.support = Support()
        self.steps = []
        self.native = None if arm == "zero_native" else Native()
        if self.native:
            self.native.net.net.register_forward_pre_hook(lambda _, a: self.steps.append(int(a[1][0])))
        fitted = MODELS / "42"
        name = f"{fold}/{arm}"
        folder = fitted / name
        assert sha_file(folder / "receipt.json") == read_json(fitted / "receipt.json")["fits"][name]
        self.net = load_head(folder, STEPS[-1])
        self.strict_seed = type(self.pure.path).__init__.__globals__["SEEDS"].index(42)

    @torch.no_grad()
    def decode(self, x, base, b, h, rate):
        rates = torch.full((len(x),), rate, device=x.device, dtype=torch.long)
        e = backtest(x, self.support)
        q = prepare(x, base, b, h, e, rates, self.arm)
        d, _ = self.net(*q, self.arm)
        return base + d

    @torch.no_grad()
    def __call__(self, x, rate):
        assert x.shape == (1, 2, 20, 32, 64) and x.isfinite().all() and rate in (1, 2)
        native_defaults()
        torch.cuda.synchronize()
        start = perf_counter()
        u = physical(self.pure.path.center(x)[0])
        pures = torch.stack([m(x, rate) for m in self.pure.path.strict])
        proxy = pures.mean(0)
        h = self.pure.point(x, u, proxy, rate)
        secant = self.pure.secant(x, rate, directions(x, self.pure.path.helper)["aligned"])
        self.steps.clear()
        if self.native:
            cond = (x - self.native.mean) / self.native.std
            b = native_map(self.native, cond, torch.zeros_like(cond))
            assert self.steps == [99, 66, 33, 0]
        else:
            b = proxy
        d, s = means((x, b, [{"rate": rate}]), h, proxy, u, secant, self.pure.fold, self.pure.path.helper)
        strict = h + s
        base = strict if self.native is None else h + d
        q = pures[self.strict_seed] if self.arm in ("history_query", "zero_native") else b
        point = self.decode(x, base, q, strict, rate)
        torch.cuda.synchronize()
        return point, base, 1000*(perf_counter()-start)


def audit():
    q, path = observed("measured")
    s = load_centres("measured")
    assert q["rows"] == s["rows"]
    _, test = fold_arrays(q["rows"], FOLDS[0])
    report = []
    for arm in ("signed", "zero_native"):
        net = Issue(arm, 0)
        for rate in (1, 2):
            i = next(j for j in test if q["rows"][j]["rate"] == rate)
            rows = slice(i, i+1)
            x = q["x"][rows].cuda().contiguous()
            h = s["anchor"][rows].cuda()
            strict = h + s["mean_history"][rows].cuda()
            b = q["pred"]["42"]["strict_full"][rows].cuda() if arm == "zero_native" else q["shared"]["native"][rows].cuda()
            anchor = strict if arm == "zero_native" else h + s["mean_native"][rows].cuda()
            frozen = net.decode(x, anchor, b, strict, rate)
            fresh, issued_base, elapsed = net(x, rate)
            rms = (fresh-frozen).square().mean().sqrt().item()
            a = (issued_base-anchor).square().mean().sqrt().item()
            assert max(rms, a) < .0002
            report.append(dict(arm=arm, file=q["rows"][i]["file"], rate=rate, denoises=len(net.steps),
                               output_rms_m_s=rms, anchor_rms_m_s=a, elapsed_ms=elapsed))
    score = pd.DataFrame(report)
    assert score.denoises.tolist() == [4,4,0,0]
    table = ROOT / "state_online.csv"
    score.to_csv(table, index=False)
    write(ROOT / "state_online.json", dict(code=sha_file(__file__), archive=sha_file(path),
          models=sha_file(MODELS / "42" / "receipt.json"), new_native_denoises=int(score.denoises.sum()),
          future_targets_read=0, products={table.name: sha_file(table)}))
    print(score.to_string(index=False), flush=True)


if __name__ == "__main__":
    configure()
    torch.set_num_threads(4)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("observed", type=Path, nargs="?")
    p.add_argument("prediction", type=Path, nargs="?")
    p.add_argument("--arm", choices=ARMS, default="signed")
    p.add_argument("--fold", type=int, choices=range(len(FOLDS)), default=0)
    p.add_argument("--rate", type=int, choices=(1,2), default=1)
    p.add_argument("--audit", action="store_true")
    a = p.parse_args()
    if a.audit:
        audit()
    else:
        if a.observed is None or a.prediction is None:
            p.error("provide the observed and prediction .npy paths")
        x = torch.as_tensor(np.load(a.observed, allow_pickle=False), dtype=torch.float32, device="cuda")
        if x.ndim == 4:
            x = x.unsqueeze(0)
        y = Issue(a.arm, a.fold)(x.contiguous(), a.rate)[0]
        np.save(a.prediction, y.cpu().numpy(), allow_pickle=False)
