"""Check replayable evidence for completed runs, including physical lead coverage."""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file
from fit_horizon_state import verify
from run_innovations import read_json

ROOT = Path(__file__).resolve().parent


def verify_run(path, receipt):
    assert sha_file(path / "definition.json") == receipt["definition"]
    total = 0
    for name, digest in receipt["fits"].items():
        child = path / name
        assert sha_file(child / "receipt.json") == digest
        r = verify(child)
        trace = pd.read_csv(child / "train.csv")
        assert np.isfinite(trace.to_numpy()).all()
        assert trace.step.tolist() == list(range(1, r["updates"] + 1))
        assert trace.gradient.iloc[0] > 0
        if "current_grad" in trace:
            assert trace[["current_grad", "support_grad", "state_grad", "decoder_grad"]].iloc[1].gt(0).all()
        total += r["updates"]
    assert total == receipt["updates"]
    return total


def run():
    updates, products, leads, plots, audits, total = 0, 0, 0, 0, 0, 0
    for path in sorted(ROOT.rglob("receipt.json")):
        folder = path.parent
        result = verify(folder)
        total += 1
        assert result.get("new_confirmation_opened", 0) == 0
        products += len(result["products"])
        if "fits" in result:
            updates += verify_run(folder, result)
        if "native_stages" in result:
            assert result["native_stages"] == [99, 66, 33, 0]
            assert result["future_labels_read"] == 0
            assert result["new_native_denoises"] == 8
            x = pd.read_csv(folder / "windows.csv")
            assert set(x.rate) == {1, 2} and x.rms_delta_m_s.max() < 2e-4
            audits += result["new_native_denoises"]
        if "curves.csv" in result["products"]:
            files = sorted(folder.glob("*.png"))
            assert files and all(Image.open(p).size == (1500, 600) for p in files)
            table = pd.read_csv(folder / "curves.csv")
            if "scope" in table:
                assert table.groupby(["scope", "rate"]).lead.nunique().eq(20).all()
                assert len(files) == 2 * len(table[["scope", "rate"]].drop_duplicates())
            else:
                assert table.lead.tolist() == list(range(1, 21))
            plots += len(files)
        for f in result["products"]:
            if f not in ("physical_leads.csv.gz", "leads_real.csv.gz", "leads_clock_swap.csv.gz", "leads_phase_shift.csv.gz"):
                continue
            data = pd.read_csv(folder / f)
            case = "boundary" if "boundary" in data else "origin"
            key = ["scope", "file", case, "arm", "seed"]
            key.extend(k for k in ("checkpoint", "rate") if k in data)
            assert not data.duplicated(key + ["lead"]).any()
            assert data.groupby(key).lead.nunique().eq(20).all() and set(data.lead) == set(range(1, 21))
            leads += len(data)
    print(f"{total} receipts, {products} products, {updates} optimizer updates, "
          f"{leads} physical lead rows, {plots} figures, {audits} audited Native stages")


if __name__ == "__main__":
    run()
