"""Downstream within-cylinder condition holdouts chosen strictly from registered metadata."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from episode_data import HERE, CAD, load_episode, file_hash, ANCHOR
from run_adaptation import setup_fit
from score_adaptation import run as score

CYLINDER = "numerical_cylinder"


def metadata():
    rows = pd.read_csv(CAD / "sim_validation_physical_receipt.csv.gz")
    scope = rows[rows.domain.eq(CYLINDER)][["file", "group"]].drop_duplicates()
    values = sorted(set(scope.group.astype(float)))
    assert len(values) >= 8
    lower, upper = np.quantile(values, [.25, .75])
    return dict(low=float(lower), high=float(upper))


def run(band, limit):
    train = setup_fit()
    operator = np.less_equal if band == "low" else np.greater_equal
    removed = {}

    def subset(role):
        p = load_episode(role)
        rows = p["meta"]
        discard = [i for i, r in enumerate(rows) if r["domain"] == CYLINDER and operator(float(r["group"]), limit)]
        removed[role] = sorted(set((r["file"], str(r["group"])) for i, r in enumerate(rows) if i in discard))
        keep = torch.tensor([i for i in range(len(rows)) if i not in set(discard)], dtype=torch.long)
        return {k: ([rows[i] for i in keep.tolist()] if k == "meta" else
                    v[keep] if isinstance(v, torch.Tensor) and len(v) == len(rows) else v)
                for k, v in p.items()}

    train.load = subset
    out = HERE / f"condition_{band}"
    train.run(out, ["adapt_matrix"], 42, 1800)
    assert removed["sim_fit"] and removed["sim_validation"]
    info_file = out / "adapt_matrix_42_1800_identity.json"
    p = json.loads(info_file.read_text())
    p.update(center=file_hash(ANCHOR), adaptation_code=file_hash(HERE / "local_response.py"),
             run_code=file_hash(HERE / "condition_control.py"),
             episodes={r: file_hash(HERE / f"{r}_identity.json") for r in train.FIT + train.VALID},
             held_band=band, threshold=limit, removed=removed)
    info_file.write_text(json.dumps(p, indent=2) + chr(10))
    score(out, [42], 1800, ["adapt_matrix"], verify_selected=False)


if __name__ == "__main__":
    for k, v in metadata().items():
        run(k, v)
