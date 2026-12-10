"""Match the held-family sample count without removing cylinder trajectories."""
import hashlib
import json
from collections import Counter

import pandas as pd
import torch

from episode_data import HERE, load_episode, file_hash, ANCHOR
from run_adaptation import setup_fit
from score_adaptation import run as score

TARGET = "numerical_cylinder"
OUTPUT = HERE / "size_matched"


def choose(rows, role):
    if role not in ("sim_fit", "sim_validation"):
        return set()
    count = Counter((r["domain"], r["file"]) for r in rows)
    size = sum(n for k, n in count.items() if k[0] == TARGET)
    files = {key: value for key, value in count.items() if key[0] != TARGET}
    assert set(count.values()) == {8}
    remaining = Counter(k[0] for k in files)
    min_kept = 3 if role == "sim_fit" else 1
    key = lambda k: hashlib.sha256(f"direction/count-control/{role}/{k[0]}/{k[1]}".encode()).hexdigest()
    removed = set()
    for row in sorted(files, key=key):
        fam = row[0]
        if remaining[fam] > min_kept and len(removed) * 8 < size:
            removed.add(row)
            remaining[fam] -= 1
    assert len(removed) * 8 == size
    return removed


def run():
    trainer = setup_fit()
    saved = {}

    def retained(role):
        data = load_episode(role)
        rows = data["meta"]
        removed = choose(rows, role)
        idx = torch.tensor([i for i, row in enumerate(rows) if (row["domain"], row["file"]) not in removed],
                           dtype=torch.long)
        saved[role] = dict(total=len(rows), retained=len(idx), identities=sorted(removed))
        return {k: ([rows[i] for i in idx.tolist()] if k == "meta" else
                    value[idx] if isinstance(value, torch.Tensor) and len(value) == len(rows) else value)
                for k, value in data.items()}

    trainer.load = retained
    trainer.run(OUTPUT, ("adapt_matrix",), 42, 1800)
    old = pd.read_csv(HERE / "held_numerical_cylinder" / "source_scope.csv")
    d = pd.read_csv(OUTPUT / "source_scope.csv")
    a = old.groupby("role").windows.sum()
    b = d.groupby("role").windows.sum()
    assert (a == b).all() and TARGET in d.domain.unique()
    report = OUTPUT / "adapt_matrix_42_1800_identity.json"
    values = json.loads(report.read_text())
    values.update(adaptation_code=file_hash(HERE / "local_response.py"), run_code=file_hash(HERE / "sample_count_control.py"),
                  center=file_hash(ANCHOR), exclusion=saved,
                  episodes={r: file_hash(HERE / f"{r}_identity.json") for r in trainer.FIT + trainer.VALID})
    report.write_text(json.dumps(values, indent=2) + chr(10))
    score(OUTPUT, [42], 1800, ["adapt_matrix"], verify_selected=False)


if __name__ == "__main__":
    run()
