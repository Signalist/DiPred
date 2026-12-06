"""Predict one corrected 20-frame field from a legal physical observation window."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from PIL import Image

from episode_data import Support
from error_transfer.local_pulse_credit import Trajectory
from error_transfer.reflected_residual_training import Reference
from fit_flow_frame import HERE, SCREEN, STEPS, restore
from fit_material import set_device
from fit_state import restored
from flow import configure
from history_basis import XOnlyCenter, native_defaults
from kinematics_data import digest, physical
from local_frame import ARMS, forward, prepare
from projected_phase import short_issues
from revision_data import load_roles
from revision_refs import compare_simple
from state_data import Native, OUT as STATE_OUT, UNIT


class Issue:
    def __init__(self, arm, seed, step):
        root = SCREEN / str(seed)
        info = json.loads((root / "receipt.json").read_text())["weights"][arm]
        self.state = restore(root, arm, step, info)
        self.arm = arm
        self.native = Native()
        self.simple = restored("simple_fit", 42)
        self.helper = Support()
        self.history = XOnlyCenter()
        norms = json.loads((STATE_OUT/"cache.json").read_text())["normalization"]
        self.mean = torch.tensor(norms["mean"], device="cuda").reshape(1, 2, 1, 1, 1)
        self.std = torch.tensor(norms["std"], device="cuda").reshape(1, 2, 1, 1, 1)
        self.steps = []

    @torch.inference_mode()
    def run(self, x):
        if x.ndim != 5 or tuple(x.shape[1:]) != (2, 20, 32, 64) or not x.isfinite().all():
            raise ValueError("expected finite [N,2,20,32,64] physical velocities")
        x = x.contiguous()
        native_defaults()
        history, _, choice, _ = self.history(x)
        support = short_issues(x, self.helper)
        configure()
        self.steps.clear()
        trace = self.native.net.net.register_forward_pre_hook(lambda _, args: self.steps.append(int(args[1][0])))
        try:
            with Trajectory(self.native) as native:
                b, _ = native.issue(Reference(None), None, x, 0)
                assert native.calls == 4 * len(x)
        finally:
            trace.remove()
        assert self.steps == [99, 66, 33, 0]
        center = b + UNIT * self.simple.encoder((x-self.mean)/self.std, (b-self.mean)/self.std)
        bank = dict(x=x, native=b, support=support, empirical=physical(choice["empirical"]),
                    strong_state_history=physical(history))
        axis, features = dict(prepare(bank, (self.arm,)))[self.arm]
        d, _, _ = forward(self.state, self.arm, axis, features)
        return center+d


@torch.inference_mode()
def audit(seed, arm):
    root = SCREEN / str(seed)
    stamp = json.loads((root / "receipt.json").read_text())
    assert stamp["code"] == digest(HERE / "fit_flow_frame.py")
    assert stamp["representation"] == digest(HERE / "local_frame.py")
    for name, info in stamp["weights"].items():
        for step, sha in info["weights"].items():
            assert digest(root / f"{name}_{step}.pt") == sha
    raw = pd.read_csv(root / "physical_leads.csv.gz")
    assert len(raw) == stamp["complete_physical_leads"]
    keys = ["panel", "stratum", "file", "origin", "shift", "arm", "checkpoint"]
    assert not raw.duplicated([*keys, "lead"]).any() and raw.groupby(keys).lead.nunique().eq(20).all()
    figures = list(root.glob("*.png"))
    assert len(figures) == 8
    for path in figures:
        with Image.open(path) as graphic:
            assert graphic.width * 2 == graphic.height * 5
    bank, index, _ = load_roles(("source_selection",), ["x", "y", "native", "simple_refit", "strong_state_history", "empirical"])
    ids = index.loc[index["shift"].eq(4)].index[:3].to_numpy()
    data = {k: v[ids] for k, v in bank.items()}
    compare_simple(data)
    engine = Issue(arm, seed, STEPS[-1])
    data["support"] = short_issues(data["x"], engine.helper)
    basis, packed = dict(prepare(data, (arm,)))[arm]
    saved = data["simple_refit"] + forward(engine.state, arm, basis, packed)[0]
    records = []
    for j, ix in enumerate(ids):
        x, y = (data[k][j:j+1] for k in ("x", "y"))
        torch.cuda.synchronize()
        start = perf_counter()
        p = engine.run(x)
        torch.cuda.synchronize()
        duration = 1e3 * (perf_counter()-start)
        expected = saved[j:j+1]
        assert p.shape == x.shape and p.isfinite().all()
        drift = float((p-expected).abs().max())
        risk_drift = float(((p-y).square().mean()/(expected-y).square().mean()-1).abs())
        assert drift < .004 and risk_drift < .012
        records.append(dict(file=index.loc[ix, "file"], denoise_steps=list(engine.steps),
                            drift_m_s=drift, relative_mse_drift=risk_drift, elapsed_ms=duration))
    pd.DataFrame(records).to_csv(root / f"online_{arm}.csv", index=False)
    evidence = dict(code=digest(Path(__file__)), fit_receipt=digest(root / "receipt.json"),
                    raw_physical_leads=len(raw), curve_images=len(figures), verified_live=len(records),
                    independent_confirmation_opened=0)
    (root / f"online_{arm}.json").write_text(json.dumps(evidence, indent=2)+"\n")
    print("Verified one native four-denoise trajectory on", len(records), "real issues", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observed", type=Path, nargs="?")
    parser.add_argument("forecast", type=Path, nargs="?")
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--arm", choices=tuple(ARMS), default="strain_signed")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--step", type=int, choices=STEPS, default=STEPS[-1])
    args = parser.parse_args()
    if not args.audit and (args.observed is None or args.forecast is None):
        parser.error("provide both .npy paths or use --audit")
    set_device()
    if args.audit:
        audit(args.seed, args.arm)
    else:
        x = torch.as_tensor(np.load(args.observed, allow_pickle=False), device="cuda", dtype=torch.float32)
        single = x.ndim == 4
        p = Issue(args.arm, args.seed, args.step).run(x[None] if single else x)
        np.save(args.forecast, (p[0] if single else p).cpu().numpy())
