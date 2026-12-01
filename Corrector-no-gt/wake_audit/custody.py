"""Attach typed evidence of adjacent-project use without inferring direct weight leakage."""
import csv
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            sha.update(block)
    return sha.hexdigest()


def main():
    home = HERE.parents[2]
    data = home / "OLD/DATASET-5PDE"
    prior = home / "TransPDE/experiments/paper_reproduction"
    with (OUT / "record_identity.csv").open() as stream:
        ids = list(csv.DictReader(stream))
    lookup = {(r["domain"], r["kind"], r["file"]):r for r in ids}
    evidence, windows = {}, []
    for path in (prior / "train.py", prior / "data.py", data / "version.json"):
        evidence[str(path.relative_to(home))] = digest(path)
    for domain in ("controlled_cylinder", "fsi", "cylinder", "foil"):
        result = prior / "reported_results/raw" / f"main_{domain}_paper_seed0/result.json"
        stats = json.loads(result.read_text())
        assert stats["dataset"] == domain and not stats["config"]["max_val_batches"]
        for path in (result, data / domain / "mean_std.pt"):
            evidence[str(path.relative_to(home))] = digest(path)
        for kind, split in (("real","train"),("numerical","train"),("real","val"),("real","test")):
            path = data / domain / "hf_dataset" / f"{split}_index_{kind}.json"
            entries = json.loads(path.read_text())
            evidence[str(path.relative_to(home))] = digest(path)
            if split != "train":
                assert stats["validation" if split == "val" else "test"]["n_samples"] == len(entries)
            starts = defaultdict(list)
            for entry in entries:
                starts[entry["sim_id"]].append(int(entry["time_id"]))
            for name, times in starts.items():
                key = (domain, kind, name)
                if key not in lookup:
                    continue
                lookup[key][f"transpde_{split}_windows"] = len(times)
                windows.append(dict(domain=domain, kind=kind, file=name, split=split,
                                    semantics="eligible optimizer pool" if split=="train" else "completed full evaluation",
                                    starts=" ".join(map(str, sorted(times))), length=40))
    for row in ids:
        if row["domain"]=="original_NACA4418":
            row["preprocessing"]="u/v, spatial stride 2, 32x64, original frame order"
            row["normalization"]="mean/std stored in original frozen diffusion checkpoint"
        if row["domain"]=="VIV":
            old = row["prior_roles"]=="historic five-case confirmation"
            row["reference_fit"] = "auxiliary clock donors only" if old else ""
            row["scored_windows"] = "primary origin 0, 20 observed then 980 future"
            if not old:
                row["scored_windows"] += " | auxiliary release 99/159, 20 observed at strides 1/2/4 then 200 future"
            folder = "complement/independent-viv" if old else "wake-audit/sealed"
            raw = HERE.parent / ".cache" / folder / (row["condition"]+".npz")
            if raw.exists():
                import numpy as np
                if not row.get("payload_sha256"):
                    row["payload_sha256"] = digest(raw)
                with np.load(raw,allow_pickle=False) as data:
                    t = data["time"].ravel()
                row["time_range"] = f"{t[0]:.8g}..{t[-1]:.8g} seconds"
                row["dt"] = str(float(np.median(np.diff(t))))
    fields = sorted(set().union(*(set(r) for r in ids)))
    with (OUT/"record_history.csv").open("w") as f:
        writer = csv.DictWriter(f, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(ids)
    with gzip.open(OUT/"transpde_windows.csv.gz","wt") as f:
        writer = csv.DictWriter(f, windows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(windows)
    (OUT/"history_sources.json").write_text(json.dumps(evidence, indent=2, sort_keys=True)+"\n")


if __name__ == "__main__":
    main()
