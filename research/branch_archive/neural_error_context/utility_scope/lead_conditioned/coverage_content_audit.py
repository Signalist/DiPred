"""Check exact cross-role velocity content and report nearest source files."""

import hashlib
import json

import numpy as np
import pandas as pd

from coefficient_coverage import DOMAIN
from direction_data import prepare, subsets
from lead_data import HERE


def frames(role):
    pool = prepare(role)
    content = {}
    for i in subsets(pool, role):
        record = pool["meta"][i]
        if record["domain"] != DOMAIN:
            continue
        per_file = content.setdefault(record["file"], set())
        for name in ("x", "y"):
            field = pool[name][i].movedim(1, 0).numpy()
            for v in field:
                per_file.add(hashlib.sha256(np.asarray(v, dtype="<f4", order="C").tobytes()).hexdigest())
    return content


def run():
    source = frames("sim_fit")
    query = frames("sim_validation")
    known = set().union(*source.values())
    rows = [dict(file=f, frames=len(v), exact_source_frames=len(v & known)) for f, v in sorted(query.items())]
    pd.DataFrame(rows).to_csv(HERE / "coefficient_content_audit.csv", index=False)
    keys = ["pool", "features", "rate", "query_file"]
    roots = pd.read_csv(HERE / "coefficient_neighbours.csv.gz")
    assert set(roots.train_file) <= set(source) and set(roots.query_file) <= set(query)
    counts = roots[roots["rank"].eq(1)].groupby(keys + ["train_file", "train_group"]).size().rename("matches")
    counts = counts.reset_index()
    counts["fraction"] = counts.matches / counts.groupby(keys).matches.transform("sum")
    counts.to_csv(HERE / "coefficient_neighbour_sources.csv", index=False)
    overlap = sum(x["exact_source_frames"] for x in rows)
    assert not overlap and set(source).isdisjoint(query)
    print(json.dumps(dict(source_files=len(source), query_files=len(query), exact_shared_frames=overlap)))


if __name__ == "__main__":
    run()
