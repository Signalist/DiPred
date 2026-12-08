"""Verify a complete published 20-to-20 evidence snapshot without rerunning DiPred."""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file
from fit_horizon_state import verify
from run_innovations import read_json

ROOT = Path(__file__).resolve().parent
FIT_NAMES = ("42_480", "7_480", "109_480")


def inspect_fit(path, counts):
    receipt = verify(path)
    identity_path = path / "definition.json"
    assert sha_file(identity_path) == receipt["definition"]
    identity = read_json(identity_path)
    native = ROOT.parent / "native_hidden_crosslead" / "captured" / "receipt.json"
    assert sha_file(native) == identity["native"]
    assert not read_json(native)["train_labels_stored"]
    for name, digest in (identity.get("files") or identity["code"]).items():
        assert sha_file(ROOT / name) == digest
    for name, digest in (identity.get("dependencies") or identity["experts"]).items():
        assert sha_file(ROOT.parent / name / "receipt.json") == digest
    assert len(receipt["fits"]) == 3 * len(identity["arms"])
    updates = 0
    for relative, digest in receipt["fits"].items():
        fit_path = path / relative
        assert sha_file(fit_path / "receipt.json") == digest
        entry = verify(fit_path)
        assert entry["definition"] == receipt["definition"]
        assert entry["updates"] == identity["budget"]
        assert entry["parameters"] == 12554
        assert entry["new_native_denoises"] == entry["new_confirmation_opened"] == 0
        trace = pd.read_csv(fit_path / "train.csv")
        assert np.isfinite(trace.to_numpy()).all()
        assert trace.step.tolist() == list(range(1, entry["updates"] + 1))
        assert trace.action_energy.iloc[0] == 0
        assert trace.head_grad.iloc[0] > 0
        assert (trace[["head_grad", "query_grad", "support_grad"]].iloc[1] > 0).all()
        counts["receipts"] += 1
        updates += entry["updates"]
    assert updates == receipt["updates"]
    views = identity.get("alternatives") or identity["frames"]
    for view in views:
        name = f"{view}_leads.csv.gz"
        assert name in receipt["products"]
        table = pd.read_csv(path / name)
        keys = ["scope", "file", "boundary", "rate", "arm", "checkpoint", "seed"]
        assert not table.duplicated(keys + ["lead"]).any()
        assert table.groupby(keys).lead.nunique().eq(20).all()
        assert set(table.lead) == set(range(1, 21))
        assert set(table.seed) == {identity["seed"]}
        assert np.isfinite(table.mse.to_numpy()).all()
        counts["physical_rows"] += len(table)
    assert receipt["new_native_denoises"] == receipt["new_confirmation_opened"] == 0
    counts["receipts"] += 1
    counts["updates"] += updates


def inspect_scores(path, counts):
    receipt = verify(path)
    assert receipt["code"] == sha_file(ROOT / "score_actual_transfer.py")
    for relative, digest in receipt["sources"].items():
        assert sha_file(ROOT.parent / relative / "receipt.json") == digest
    assert receipt["new_native_denoises"] == receipt["new_confirmation_opened"] == 0
    products = receipt["figure_products"]
    for name, digest in products.items():
        item = path / name
        assert sha_file(item) == digest
        if item.suffix == ".png":
            with Image.open(item) as image:
                assert image.size == (1500, 600)
            counts["figures"] += 1
        elif item.name == "curves.csv":
            rows = pd.read_csv(item)
            assert set(rows.lead) == set(range(1, 21))
            for (scope, rate), curve in rows.groupby(["scope", "rate"]):
                assert sorted(curve.lead) == list(range(1, 21))
                for metric in ("mse", "correction"):
                    figure = item.parent / f"{scope}_{rate}_{metric}.png"
                    assert str(figure.relative_to(path)) in products
    counts["receipts"] += 1


if __name__ == "__main__":
    counts = dict(receipts=0, updates=0, physical_rows=0, figures=0)
    for name in FIT_NAMES:
        inspect_fit(ROOT / "fits" / name, counts)
    inspect_fit(ROOT / "two_directions" / "42_480", counts)
    inspect_scores(ROOT / "score" / "42_480", counts)
    inspect_scores(ROOT / "score" / "42_7_109_480", counts)
    inspect_scores(ROOT / "two_directions" / "score", counts)
    print(counts)
