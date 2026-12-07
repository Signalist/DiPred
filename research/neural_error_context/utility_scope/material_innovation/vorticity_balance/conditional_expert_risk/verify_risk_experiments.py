"""Verify completed research receipts, trained artifacts and source-original lead coverage."""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file
from fit_horizon_state import verify

ROOT = Path(__file__).resolve().parent


def verify_leads(path):
    q = pd.read_csv(path)
    k = ["scope", "file", "rate"]
    k += ["boundary"] if "boundary" in q else ["origin"]
    k += ["arm"]
    k += [col for col in ("seed", "checkpoint") if col in q]
    if q.rate.isna().all():
        k.remove("rate")
    assert not q.duplicated(k + ["lead"]).any()
    assert q.groupby(k, dropna=False).lead.nunique().eq(20).all()
    assert set(q.lead) == set(range(1, 21))
    return len(q)


def inspect_fit(root, note):
    assert sha_file(root / "definition.json") == note["definition"]
    total = 0
    for k, sha in note["fits"].items():
        assert sha_file(root / k / "receipt.json") == sha
        child = verify(root / k)
        trace = pd.read_csv(root / k / "train.csv")
        assert np.isfinite(trace.to_numpy()).all()
        assert trace.step.tolist() == list(range(1, child["updates"] + 1))
        assert trace.gradient.iloc[0] > 0
        total += child["updates"]
    assert total == note["updates"]
    return total


def run():
    totals = dict(receipts=0, products=0, updates=0, physical_rows=0, figures=0, native_steps=0)
    for file in sorted(ROOT.rglob("receipt.json")):
        folder = file.parent
        note = verify(folder)
        assert note.get("new_confirmation_opened", 0) == 0
        totals["receipts"] += 1
        totals["products"] += len(note["products"])
        if "fits" in note:
            totals["updates"] += inspect_fit(folder, note)
        if "native_stages" in note:
            assert note["native_stages"] == [99, 66, 33, 0]
            assert note["future_labels_read"] == 0 and note["new_native_denoises"] == 8
            table = pd.read_csv(folder / "windows.csv")
            assert set(table.rate) == {1, 2} and table.rms_delta_m_s.max() < 2e-4
            totals["native_steps"] += note["new_native_denoises"]
        for name in note["products"]:
            if name in ("physical_leads.csv.gz", "oracle_leads.csv.gz", "moment_leads.csv.gz"):
                length = verify_leads(folder / name)
                if not name.startswith("moment"):
                    totals["physical_rows"] += length
        if "curves.csv" in note["products"]:
            curves = pd.read_csv(folder / "curves.csv")
            figs = sorted(folder.glob("*.png"))
            assert figs and all(Image.open(p).size == (1500, 600) for p in figs)
            if "scope" in curves:
                assert curves.groupby(["scope", "rate"]).lead.nunique().eq(20).all()
                assert len(figs) == 2 * len(curves[["scope", "rate"]].drop_duplicates())
            else:
                assert curves.lead.tolist() == list(range(1, 21))
            totals["figures"] += len(figs)
    print(totals, flush=True)


if __name__ == "__main__":
    run()
