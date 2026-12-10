"""Verify grouped velocity errors, plots and source model hashes."""
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
SIGNED = HERE.parent / "signed_transfer"
KEYS = ["role", "domain", "file", "member", "origin", "rate", "arm", "seed"]


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def test(path):
    return sha(path.read_bytes())


def model_code():
    paths = list(HERE.glob("*.py")) + list(HERE.glob("*snapshot.py.gz"))
    return {sha(gzip.decompress(p.read_bytes()) if p.suffix == ".gz" else p.read_bytes()) for p in paths}


def run():
    out = {}
    known = model_code()
    for name in ("screen", "replicate", "strong_pilot", "strong_replicate", "strong_ablation"):
        folder = HERE / name
        raw = pd.read_csv(folder / "physical_leads.csv.gz", low_memory=False)
        assert not raw.duplicated(KEYS + ["lead"]).any() and (raw.groupby(KEYS).lead.nunique() == 20).all()
        f = raw.groupby(KEYS)[["mse", "dynamic", "mean_field"]].mean()
        assert np.allclose(f.mse, f.dynamic + f.mean_field, atol=1e-11, rtol=4e-6)
        pictures = list((folder / "figures").glob("*.png"))
        if name != "strong_ablation":
            assert len(pictures) == 22 and all(Image.open(i).size == (1500, 600) for i in pictures)
        curve = pd.read_csv(folder / "curves.csv")
        groups = ["role", "domain", "rate", "arm", "seed"]
        assert set(curve.lead) == set(range(1, 21)) and (curve.groupby(groups).lead.nunique() == 20).all()
        lock = json.loads((folder / "score_receipt.json").read_text())
        for n, h in lock["weights"].items():
            p = folder / n
            meta = json.loads((folder / (p.stem + "_identity.json")).read_text())
            assert test(p) == h == meta["checkpoint_sha"]
            assert {meta["resolved_model_code"], meta["runner_code"]}.issubset(known)
            assert meta["code"] == test(SIGNED / "fit_signed.py")
        audits_count = 0
        if (folder / "issue_audit.csv").exists():
            a = pd.read_csv(folder / "issue_audit.csv")
            assert a.prefix_unchanged.all() and (a.matched_batch_max_abs < 2.5e-5).all()
            assert (a.denoises == np.where(a.arm.str.startswith("history_"), 0, 4)).all()
            audits_count = len(a)
        out[name] = dict(rows=len(raw), windows=len(f), figures=len(pictures), checks=len(lock["weights"]),
                         cold_issue_models=audits_count)
    (HERE / "delivery_audit.json").write_text(json.dumps(out, indent=2) + "\n")
    print(out)


if __name__ == "__main__":
    run()
