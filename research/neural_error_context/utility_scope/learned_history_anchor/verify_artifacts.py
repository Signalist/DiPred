import csv
import hashlib
import json
import math
from pathlib import Path

import pandas as pd
from PIL import Image


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for slab in iter(lambda: f.read(1 << 19), b""):
            digest.update(slab)
    return digest.hexdigest()


report = {"fit_families": {}, "valid_receipts": 0, "verified_product_hashes": 0,
          "new_confirmation_opened": 0, "source_head_draw_counts": {}, "verification_version": 1}
for path in sorted(Path(".").rglob("receipt.json")):
    raw = json.loads(path.read_text())
    assert raw.get("new_confirmation_opened", 0) == 0, path
    assert raw.get("new_native_denoises", 0) == 0, path
    for name, expected in raw.get("products", {}).items():
        p = path.parent / name
        assert sha(p) == expected, p
        report["verified_product_hashes"] += 1
    report["valid_receipts"] += 1

for family, count in [("fit", 90), ("query_controls", 75), ("second_history", 6)]:
    logs = sorted(Path(family).rglob("train.csv"))
    assert len(logs) == count
    step2, weights = [], []
    for p in logs:
        with p.open(newline="") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 480, p
        assert [int(v["step"]) for v in rows] == list(range(1,481)), p
        for row in rows:
            assert all(math.isfinite(float(v)) for v in row.values()), p
        assert float(rows[0]["along_energy"]) == float(rows[0]["outside_energy"]) == 0.0, p
        assert float(rows[0]["query_gradient"]) == 0.0, p
        assert float(rows[1]["query_gradient"]) > 0.0, p
        training = json.loads((p.parent/"receipt.json").read_text())
        assert training["parameters"] == 20400, p
        step2.append(float(rows[1]["query_gradient"]))
        weights.extend([p.parent/"step240.pt",p.parent/"step480.pt"])
    report["fit_families"][family] = {"fits":len(logs),"updates":len(logs)*480,"weights":len(weights),
                                     "lowest_step2_query_grad":min(step2)}
draw = {}
for x in sorted(Path("fit").glob("*/*/draws.csv.gz")):
    n = len(set(pd.read_csv(x).source_index))
    draw[str(x.parent.parent.name)+"/"+x.parent.name] = n
assert len(draw) == 15
report["source_head_draw_counts"] = draw
report["total_optimizer_steps"] = sum(x["updates"] for x in report["fit_families"].values())
book_files = list(Path(".").rglob("physical_leads.csv.gz"))
for p in book_files:
    if "common_clock" in p.parts:
        continue
    keys = ["domain","panel","arm","checkpoint","seed","input_sha256","lead"]
    a = pd.read_csv(p,usecols=keys)
    assert not a.duplicated(keys).any(), p
    counts = a.groupby(keys[:-1]).lead.agg(["size","min","max"])
    assert ((counts["size"] == 20) & (counts["min"] == 1) & (counts["max"] == 20)).all(), p
report["verified_twenty_lead_books"] = len(book_files)-1
for scope in ["source_balanced","source_released","development","simulation"]:
    scored = json.loads((Path("scores")/scope/"receipt.json").read_text())
    assert scored["seeds"] == [42,7,109], scope
    assert len(scored["fits"]) == (24 if scope.startswith("source") else 6), scope
    assert (Path("composition")/scope/"receipt.json").exists(), scope
for scope in ["source_released","development","simulation"]:
    assert (Path("composition_observation")/scope/"receipt.json").exists(), scope
pairs = list(Path("issuance").glob("pair_*/receipt.json"))
assert len(pairs) == 6
assert len({tuple(json.loads(p.read_text())["origin"]["source_exclusion"]) for p in pairs}) == 6
report["double_exclusion_issue_banks"] = len(pairs)
images = sorted(Path("curves").glob("*.png"))
assert len(images) == 36
for p in images:
    with Image.open(p) as f:
        assert f.size == (1500,600), p
report["verified_plots"] = len(images)
smoke = json.loads(Path("live_smoke.json").read_text())
assert smoke["new_native_denoises"] == 4 and smoke["true_future_used"] is False
assert smoke["new_confirmation_opened"] == 0 and smoke["configurations"]["observation_only"]["native_denoises"] == 0
assert sha(Path("infer_anchor.py")) == smoke["code"]
report["new_live_native_denoises"] = 4
Path("verification.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
print(report)
