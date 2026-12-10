"""Read an observation and issue a twenty-frame forecast with the frozen four-step backbone."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from capture_early import HERE, LABELS, capture, load
from early_model import ARMS, correction, midpoint
from episode_data import Support
from fit_early import OUT, STEPS, prediction, restore
from fit_material import set_device
from fit_state import restored
from flow import configure
from history_basis import native_defaults
from kinematics_data import digest
from projected_phase import short_issues
from revision_data import ReferenceIssue
from state_data import UNIT


class EarlyIssue:
    def __init__(self, seed, arm, step):
        root = OUT / str(seed)
        self.arm = arm
        self.model = restore(root, arm, step, json.loads((root / "receipt.json").read_text()))
        self.references = ReferenceIssue()
        self.simple = restored("simple_fit", 42)
        self.helper = Support()
        self.calls = 0

    @torch.inference_mode()
    def __call__(self, x):
        if x.ndim != 5 or tuple(x.shape[1:]) != (2, 20, 32, 64) or not x.isfinite().all():
            raise ValueError("expected finite past velocity [N,2,20,32,64]")
        x = x.contiguous()
        configure()
        native = self.references.native.native
        refs, features, self.calls = capture(native, x, self.references)
        b = refs["native"]
        p = b + UNIT * self.simple.encoder((x-native.mean)/native.std, (b-native.mean)/native.std)
        native_defaults()
        bank = dict(refs, **features, x=x, simple_refit=p, support=short_issues(x, self.helper))
        delta, _ = correction(self.model, bank, self.arm)
        return midpoint(bank) + delta


@torch.inference_mode()
def audit(seed):
    root = OUT / str(seed)
    ledger = json.loads((root / "receipt.json").read_text())
    assert ledger["code"] == digest(HERE / "fit_early.py")
    assert ledger["model"] == digest(HERE / "early_model.py")
    assert ledger["archive"] == digest(HERE / "archive" / "receipt.json")
    _, (data, index, _) = load()
    selected = index.loc[~index.file.duplicated()].index[:3].to_numpy()
    note = []
    issue = EarlyIssue(seed, "early_hidden", STEPS[-1])
    offline = prediction(issue.model, {k: v[selected] for k, v in data.items()}, issue.arm)
    for j, i in enumerate(selected):
        x = data["x"][i:i+1]
        torch.cuda.synchronize()
        start = perf_counter()
        actual = issue(x)
        torch.cuda.synchronize()
        elapsed = 1_000 * (perf_counter()-start)
        expected = offline[j:j+1]
        drift = (actual-expected).abs().max().item()
        y = data["y"][i:i+1]
        relative_mse = ((actual-y).square().mean()/(expected-y).square().mean()-1).abs().item()
        assert issue.calls == 4 and actual.shape == x.shape and drift < 3e-4 and relative_mse < .005
        note.append(dict(file=index.loc[i, "file"], origin=int(index.loc[i, "origin"]),
                         denoise_steps=list(LABELS), calls=issue.calls, elapsed_ms=elapsed,
                         max_difference_m_s=drift, relative_mse_difference=relative_mse))
    pd.DataFrame(note).to_csv(root / "online.csv", index=False)
    stamp = dict(code=digest(Path(__file__)), learner=digest(root / "receipt.json"), verified_windows=len(note),
                 denoises_per_issue=4, independent_confirmation_opened=0)
    (root / "online.json").write_text(json.dumps(stamp, indent=2) + "\n")
    print("Verified", len(note), "independent observed-only executions", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("history", nargs="?", type=Path)
    p.add_argument("forecast", nargs="?", type=Path)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--arm", choices=ARMS, default="early_hidden")
    p.add_argument("--step", type=int, choices=STEPS, default=STEPS[-1])
    p.add_argument("--audit", action="store_true")
    a = p.parse_args()
    if (a.history is None or a.forecast is None) and not a.audit:
        p.error("supply two .npy paths or --audit")
    set_device()
    if a.audit:
        audit(a.seed)
    else:
        x = torch.as_tensor(np.load(a.history, allow_pickle=False), dtype=torch.float32, device="cuda")
        is_single = x.ndim == 4
        pred = EarlyIssue(a.seed, a.arm, a.step)(x[None] if is_single else x)
        np.save(a.forecast, (pred[0] if is_single else pred).cpu().numpy())


if __name__ == "__main__":
    main()
