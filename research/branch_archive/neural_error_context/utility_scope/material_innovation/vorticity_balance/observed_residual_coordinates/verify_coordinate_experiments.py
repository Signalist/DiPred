"""Verify evidence receipts, optimized updates, complete leads, and native audit calls."""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file
from fit_horizon_state import verify

ROOT = Path(__file__).resolve().parent


def inspect_train(path, stamp):
    assert sha_file(path/"definition.json") == stamp["definition"]
    total = 0
    for k, proof in stamp["fits"].items():
        assert sha_file(path/k/"receipt.json") == proof
        entry = verify(path/k)
        trace = pd.read_csv(path/k/"train.csv")
        assert np.isfinite(trace.to_numpy()).all()
        assert trace.step.tolist() == list(range(1, entry["updates"]+1))
        assert trace.gradient.iloc[0] > 0
        total += entry["updates"]
    assert total == stamp["updates"]
    return total


def inspect_leads(path):
    q = pd.read_csv(path)
    keys = ["scope", "file", "rate", "arm", "seed"]
    if "checkpoint" in q:
        keys.append("checkpoint")
    keys.append("boundary" if "boundary" in q else "origin")
    assert not q.duplicated(keys+["lead"]).any()
    assert q.groupby(keys, dropna=False).lead.nunique().eq(20).all()
    assert set(q.lead) == set(range(1, 21))
    return len(q)


def run():
    counts = dict(receipts=0, products=0, updates=0, physical_rows=0, figures=0, native_steps=0)
    for file in sorted(ROOT.rglob("receipt.json")):
        if "failures" in file.relative_to(ROOT).parts:
            verify(file.parent)
            continue
        path = file.parent
        stamp = verify(path)
        counts["receipts"] += 1
        counts["products"] += len(stamp["products"])
        assert not stamp.get("new_confirmation_opened", 0)
        if "fits" in stamp:
            counts["updates"] += inspect_train(path, stamp)
        if "native_stages" in stamp:
            assert stamp["native_stages"] == [99,66,33,0] and stamp["new_native_denoises"] == 8
            assert not stamp["future_labels_read"]
            q = pd.read_csv(path/"windows.csv")
            assert set(q.rate) == {1,2} and q.rms_delta_m_s.max() < 2e-4
            counts["native_steps"] += 8
        if "physical_leads.csv.gz" in stamp["products"]:
            counts["physical_rows"] += inspect_leads(path/"physical_leads.csv.gz")
        if "curves.csv" in stamp["products"]:
            points = pd.read_csv(path/"curves.csv")
            files = sorted(path.glob("*.png"))
            assert files and all(Image.open(f).size == (1500,600) for f in files)
            if "scope" in points:
                assert points.groupby(["scope","rate"]).lead.nunique().eq(20).all()
                assert len(files) == 2*len(points[["scope","rate"]].drop_duplicates())
            else:
                assert points.lead.tolist() == list(range(1,21))
            counts["figures"] += len(files)
    print(counts, flush=True)


if __name__ == "__main__":
    run()
