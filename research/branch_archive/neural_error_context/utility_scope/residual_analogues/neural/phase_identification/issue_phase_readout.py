"""Issue a local phase correction from a physical 20-frame observation window."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from PIL import Image
import torch

from episode_data import Support
from error_transfer.local_pulse_credit import Trajectory
from error_transfer.reflected_residual_training import Reference
from fit_material import set_device
from fit_phase import HERE, OUTPUT, STEPS, restore
from fit_state import restored
from flow import configure
from history_basis import XOnlyCenter, native_defaults
from kinematics_data import digest, physical
from phase_readout import ARMS, delta, features
from projected_phase import short_issues
from revision_data import load_roles
from revision_refs import compare_simple
from state_data import Native, OUT as STATE_OUT, UNIT


class Issuer:
    def __init__(self, arm, seed, step):
        root = OUTPUT / str(seed)
        lock = json.loads((root / "receipt.json").read_text())
        self.arm = arm
        self.model = restore(root, arm, step, lock["weights"])
        self.native = Native()
        self.simple = restored("simple_fit", 42)
        self.aux = Support()
        self.history = XOnlyCenter() if arm == "history_query" else None
        normal = json.loads((STATE_OUT / "cache.json").read_text())["normalization"]
        self.mean = torch.as_tensor(normal["mean"], device="cuda").reshape(1, 2, 1, 1, 1)
        self.std = torch.as_tensor(normal["std"], device="cuda").reshape(1, 2, 1, 1, 1)
        self.steps = []

    @torch.inference_mode()
    def __call__(self, x):
        if x.ndim != 5 or tuple(x.shape[1:]) != (2, 20, 32, 64) or not x.isfinite().all():
            raise ValueError("expected finite [N,2,20,32,64] physical velocity")
        x = x.contiguous()
        configure()
        self.steps = []
        stop = self.native.net.net.register_forward_pre_hook(lambda _, args: self.steps.append(int(args[1][0])))
        try:
            with Trajectory(self.native) as trace:
                b, _ = trace.issue(Reference(None), None, x, 0)
                assert trace.calls == 4 * len(x)
        finally:
            stop.remove()
        assert self.steps == [99, 66, 33, 0]
        p = b + UNIT * self.simple.encoder((x - self.mean) / self.std, (b - self.mean) / self.std)
        native_defaults()
        history = physical(self.history(x)[2]["empirical"]) if self.history is not None else b
        context, odd, even = features(dict(x=x, native=b, simple_refit=p, empirical=history,
                                           support=short_issues(x, self.aux)))
        q, _ = self.model(*context[self.arm])
        return p + delta(odd, even, q, self.arm)


@torch.inference_mode()
def audit(seed):
    root = OUTPUT / str(seed)
    lock = json.loads((root / "receipt.json").read_text())
    for name, path in {"code": HERE / "fit_phase.py", "readout": HERE / "phase_readout.py",
                       "renderer": HERE / "phase_directions.py"}.items():
        assert lock[name] == digest(path)
    for arm, weights in lock["weights"].items():
        for step, sha in weights["weights"].items():
            assert sha == digest(root / f"{arm}_{step}.pt")
    frame = pd.read_csv(root / "physical_leads.csv.gz")
    assert len(frame) == lock["scored_leads"]
    window = ["panel", "stratum", "file", "origin", "shift", "arm", "checkpoint"]
    assert not frame.duplicated([*window, "lead"]).any()
    assert frame.groupby(window).lead.nunique().eq(20).all()
    figures = list(root.glob("*.png"))
    assert len(figures) == 8
    for graphic in figures:
        with Image.open(graphic) as image:
            assert image.width * 2 == image.height * 5
    engine = Issuer("phase", seed, STEPS[-1])
    source, index, _ = load_roles(("source_selection",), ["x", "y", "native", "simple_refit", "empirical"])
    ids = index.loc[index["shift"].eq(4)].index[:3].to_numpy()
    samples = {key: value[ids] for key, value in source.items()}
    compare_simple(samples)
    samples["support"] = short_issues(samples["x"], engine.aux)
    common, odd, even = features(samples)
    q, _ = engine.model(*common[engine.arm])
    cached = samples["simple_refit"] + delta(odd, even, q, engine.arm)
    output = []
    for i, ix in enumerate(ids):
        x, y = (samples[k][i:i+1] for k in ("x", "y"))
        torch.cuda.synchronize()
        start = perf_counter()
        result = engine(x)
        torch.cuda.synchronize()
        elapsed = (perf_counter() - start) * 1000
        expected = cached[i:i+1]
        assert result.shape == x.shape and torch.isfinite(result).all()
        physical_difference = float((result - expected).abs().max())
        mse_difference = float(((result - y).square().mean() / (expected - y).square().mean() - 1).abs())
        assert physical_difference < .004 and mse_difference < .012
        output.append(dict(file=index.loc[ix, "file"], denoise_steps=engine.steps, max_drift_m_s=physical_difference,
                           relative_mse_drift=mse_difference, elapsed_ms=elapsed))
    pd.DataFrame(output).to_csv(root / "online.csv", index=False)
    stamp = dict(code=digest(Path(__file__)), training_receipt=digest(root / "receipt.json"), live_windows=len(output),
                 figures=len(figures), raw_physical_rows=len(frame), confirmation_opened=0)
    (root / "online_receipt.json").write_text(json.dumps(stamp, indent=2) + "\n")
    print("Verified real single-trajectory phase forecasts:", len(output), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observed", type=Path, nargs="?")
    parser.add_argument("forecast", type=Path, nargs="?")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--step", type=int, choices=STEPS, default=STEPS[-1])
    parser.add_argument("--arm", choices=ARMS, default="phase")
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    if not args.audit and (args.observed is None or args.forecast is None):
        parser.error("supply both NumPy paths, or use --audit")
    set_device()
    if args.audit:
        audit(args.seed)
    else:
        x = torch.as_tensor(np.load(args.observed, allow_pickle=False), dtype=torch.float32, device="cuda")
        single = x.ndim == 4
        p = Issuer(args.arm, args.seed, args.step)(x[None] if single else x)
        np.save(args.forecast, (p[0] if single else p).cpu().numpy())
