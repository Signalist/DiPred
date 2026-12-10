"""Run a trained origin-coverage comparison with one native 20-frame forecast."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from PIL import Image

from fit_material import set_device
from issue_measured import Issue
from kinematics_data import digest
from measured_attention import ANCHOR, available
from projected_phase import short_issues
from revision_data import load_roles
from revision_refs import compare_simple

HERE = Path(__file__).resolve().parent
OUT = HERE / "origin_fit"
SCHEDULES = ("repeat_base", "shifted_real")
ARMS = ("signed_native", "motion_native")


def open_issue(schedule, arm, step):
    lock = json.loads((OUT / "receipt.json").read_text())
    path = OUT / schedule / f"{arm}_{step}.pt"
    assert digest(path) == lock["trained_heads"][schedule][arm]["weights"][str(step)]
    engine = Issue(arm)
    engine.model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return engine


@torch.inference_mode()
def audit():
    lock = json.loads((OUT / "receipt.json").read_text())
    assert lock["code"] == digest(HERE / "fit_origin_views.py")
    for schedule, heads in lock["trained_heads"].items():
        for arm, info in heads.items():
            for step, sha in info["weights"].items():
                assert digest(OUT / schedule / f"{arm}_{step}.pt") == sha
    frames = pd.read_csv(OUT / "physical_leads.csv.gz")
    assert len(frames) == lock["raw_physical_rows"] == 75600
    identity = ["panel", "stratum", "file", "origin", "shift", "arm", "checkpoint"]
    assert not frames.duplicated([*identity, "lead"]).any()
    assert frames.groupby(identity).lead.nunique().eq(20).all()
    figures = sorted([*OUT.glob("*.png"), *(HERE / "records").glob("*.png")])
    assert len(figures) == 12
    for path in figures:
        with Image.open(path) as figure:
            assert figure.width * 2 == figure.height * 5
    engine = open_issue("shifted_real", "signed_native", 720)
    fields = ["x", "y", "native", ANCHOR, "strong_state_history", "empirical"]
    bank, index, _ = load_roles(("source_selection",), fields)
    ids = index.loc[index["shift"].eq(4)].index[:3].to_numpy()
    views = {key: value[ids] for key, value in bank.items()}
    compare_simple(views)
    views["support"] = short_issues(views["x"], engine.aux)
    features = available(views, engine.arm)
    cached = views[ANCHOR] + engine.model(*features, engine.arm)[0]
    results = []
    for i, ix in enumerate(ids):
        torch.cuda.synchronize()
        start = perf_counter()
        forecast, _ = engine.run(views["x"][i:i + 1])
        torch.cuda.synchronize()
        runtime_ms = 1000 * (perf_counter() - start)
        assert forecast.shape == (1, 2, 20, 32, 64) and forecast.isfinite().all()
        expected = cached[i:i + 1]
        target = views["y"][i:i + 1]
        drift = float((forecast - expected).abs().max())
        score_drift = float(((forecast - target).square().mean() / (expected - target).square().mean() - 1).abs())
        assert drift < .004 and score_drift < .012, (drift, score_drift)
        results.append(dict(file=index.loc[ix, "file"], denoise_steps=engine.steps, field_drift_m_s=drift,
                            relative_mse_drift=score_drift, elapsed_ms=runtime_ms))
    pd.DataFrame(results).to_csv(OUT / "online.csv", index=False)
    receipt = dict(code=digest(Path(__file__)), training_receipt=digest(OUT / "receipt.json"),
                   live_windows=len(results), figures=len(figures), raw_physical_rows=len(frames), confirmation_opened=0)
    (OUT / "online_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print("Verified measured origin forecast on", len(results), "real windows", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observed", type=Path, nargs="?")
    parser.add_argument("forecast", type=Path, nargs="?")
    parser.add_argument("--schedule", choices=SCHEDULES, default="shifted_real")
    parser.add_argument("--arm", choices=ARMS, default="signed_native")
    parser.add_argument("--step", type=int, choices=(360, 720), default=720)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    if not args.audit and (args.observed is None or args.forecast is None):
        parser.error("supply the observed and forecast NumPy paths, or use --audit")
    set_device()
    if args.audit:
        audit()
    else:
        window = torch.as_tensor(np.load(args.observed, allow_pickle=False), device="cuda", dtype=torch.float32)
        single = window.ndim == 4
        forecast, _ = open_issue(args.schedule, args.arm, args.step).run(window[None] if single else window)
        np.save(args.forecast, (forecast[0] if single else forecast).cpu().numpy())
