"""Issue frozen forecasts once per new development window and then score them."""
import argparse
from collections import defaultdict
from types import SimpleNamespace

import pandas as pd
import torch

from acquire import CACHE, save, take_source
from acquire_poitiers import CACHE as OLD_CACHE, sha_file, write
from analyze_alignment import render
from fit_coverage import records
from issue_prospective_band import Forecaster
from lock_models import LOCK
from prepare_piv import OUTPUT as REGISTER, ROOT
from register_prospective_band import fingerprints
from run_innovations import read_json
from score_coverage import compare
from score_external import GZIP
from score_grouped import grouped_bounds
from train_prefix import configure

ISSUE = ROOT / "issued.json"
TARGET = ROOT / "target.json"
OUT = ROOT / "score"
COMMON = ("native", "simple_refit", "strong_direct", "ordinary_logit", "ordinary_ridge", "strong_state_history", "empirical")
DISPLAY = dict(native="Native DiPred", simple_refit="SimpleRes", strong_direct="Strong direct",
               ordinary_ridge="Ordinary ridge", strong_state_history="Frozen history",
               full="Released full-band", strict_full="Released strict history")
METHODS = ("full", "strict_full")


def observations():
    receipt = ROOT / "observed.json"
    r = read_json(receipt)
    path = CACHE / r["path"]
    assert r["registration"] == sha_file(REGISTER) and r["tensor"] == sha_file(path)
    return torch.load(path, map_location="cpu", weights_only=False), sha_file(receipt)


def issue():
    source, obs = observations()
    if ISSUE.exists():
        proof = read_json(ISSUE)
        assert proof["observed"] == obs and proof["tensor"] == sha_file(CACHE / proof["path"])
        return
    engine = Forecaster()
    result = defaultdict(dict)
    x = source["x"]
    native_calls = 0
    t = pd.DataFrame(source["rows"])
    for r, v in t.groupby("rate"):
        batch = v.index.tolist()
        for j in range(0, len(batch), 4):
            ids = batch[j:j + 4]
            common, candidates = engine(x[ids].cuda(), int(r))
            assert engine.spatial.engine.steps == [99, 66, 33, 0]
            calls = engine.spatial.engine.reference.denoises
            assert calls == 4 * len(ids)
            native_calls += calls
            for name in COMMON:
                result[name].update(zip(ids, common[name]))
            for seed, predictions in candidates.items():
                for arm in METHODS:
                    result[f"{arm}/{seed}"].update(zip(ids, predictions[arm]))
        print("clock", r, "windows issued", len(batch), flush=True)
    assert all(len(v) == len(t) for v in result.values()) and native_calls == 4 * len(t)
    pred = {arm: torch.stack([array[j] for j in range(len(t))]) for arm, array in result.items()}
    path = CACHE / f"expanded-piv-{obs[:20]}-issued.pt"
    save(dict(rows=source["rows"], pred=pred), path)
    write(ISSUE, dict(code=sha_file(__file__), observed=obs, frozen=sha_file(LOCK), path=path.name,
          tensor=sha_file(path), native_denoises=native_calls, files=t.file.nunique(),
          windows=len(t), target_values_read=0, new_confirmation_opened=0))


def target(issued, x):
    if TARGET.exists():
        receipt = read_json(TARGET)
        path = CACHE / receipt["path"]
        assert receipt["issue"] == sha_file(ISSUE) and receipt["tensor"] == sha_file(path)
        return torch.load(path, map_location="cpu", weights_only=True)["y"]
    old = read_json(ROOT.parent / "independent_cylinder/modality_issue.json")
    old_reg = ROOT.parent / "independent_cylinder/modality_registration.json"
    path = OLD_CACHE / f"modality-{sha_file(old_reg)[:20]}-target.pt"
    reference = read_json(ROOT.parent / "independent_cylinder/modality_target.json")
    assert sha_file(path) == reference["tensor"]
    old_y = torch.load(path, map_location="cpu", weights_only=True)["y"]
    observed_file = OLD_CACHE / f"modality-{sha_file(old_reg)[:20]}-issued.pt"
    assert sha_file(observed_file) == old["tensor"]
    old_x = torch.load(observed_file, map_location="cpu", weights_only=False)["x"]
    history = set.union(*(fingerprints(velocity) for velocity in torch.cat((old_x, old_y))))
    reg = read_json(REGISTER)
    rows, labels = [], []
    for r in reg["source"]:
        y, windows = take_source(r, "target")
        future = set.union(*(fingerprints(v) for v in y))
        n, k = len(rows), len(windows)
        observed_frames = set.union(*(fingerprints(v) for v in x[n:n+k]))
        assert not history.intersection(future | observed_frames)
        history.update(future | observed_frames)
        rows.extend(windows)
        labels.append(y)
    assert rows == issued["rows"] and old["files"] == 16
    y = torch.cat(labels)
    file = CACHE / f"expanded-piv-{sha_file(ISSUE)[:20]}-targets.pt"
    save(dict(y=y), file)
    write(TARGET, dict(tensor=sha_file(file), path=file.name, issue=sha_file(ISSUE), rows=len(rows),
          previous_target=reference["tensor"], cross_original_exact_overlap=0))
    return y


def score():
    OUT.mkdir(exist_ok=True)
    obs, obs_sha = observations()
    lock = read_json(ISSUE)
    p = CACHE / lock["path"]
    assert lock["observed"] == obs_sha and lock["tensor"] == sha_file(p)
    packet = torch.load(p, map_location="cpu", weights_only=False)
    assert obs["rows"] == packet["rows"]
    y = target(packet, obs["x"])
    rows = [dict(a, case=str(a["group"]), actual_dt_s=a["dt"], source_equivalent_dt_s=a["dt"]) for a in packet["rows"]]
    q = SimpleNamespace(rows=rows, target=y, mask=torch.ones_like(y[:, 0], dtype=torch.bool))
    parts = []
    for arm, pred in packet["pred"].items():
        label, mark, seed = arm.partition("/")
        parts.extend(records(q, pred, "expanded_piv", label, 0, int(seed) if mark else 0))
    raw = pd.DataFrame(parts)
    keys = ["file", "boundary", "rate", "arm", "seed"]
    assert not raw.duplicated(keys + ["lead"]).any() and raw.groupby(keys).lead.nunique().eq(20).all()
    raw.to_csv(OUT / "physical_leads.csv.gz", index=False, compression=GZIP)
    comparisons = []
    for mode, q in (("full", raw), ("common", raw[(raw.rate.eq(1) & raw.lead.mod(2).eq(0)) |
                                                  (raw.rate.eq(2) & raw.lead.le(10))])):
        t = q.assign(clock=q.rate, label=q.arm).groupby(["domain", "group", "file", "clock", "label"], as_index=False).mse.mean()
        for arm in ("full", "strict_full", "ordinary_ridge"):
            for cmp in ("native", "simple_refit", "strong_state_history", "ordinary_ridge", "strict_full"):
                if arm == cmp:
                    continue
                ci, n = grouped_bounds(t, "mse", arm, cmp)
                for row in compare(t, "mse", arm, cmp):
                    if row["domain"] != "macro":
                        j = row["rate"]
                        comparisons.append(dict(view=mode, arm=arm, reference=cmp, groups=n,
                                    group_lo=ci[0, j], group_hi=ci[1, j], **row))
    scores = pd.DataFrame(comparisons)
    scores.to_csv(OUT / "paired.csv", index=False)
    for rate, data in raw[raw.arm.isin(DISPLAY)].groupby("rate"):
        lead = data.groupby(["file", "arm", "lead"]).mse.mean().groupby(level=["arm", "lead"]).mean().unstack("arm")
        assert lead.index.tolist() == list(range(1, 21))
        render(lead, DISPLAY, OUT / f"rate{rate}")
    write(OUT / "receipt.json", dict(code=sha_file(__file__), issued=sha_file(ISSUE), target=sha_file(TARGET),
          products={p.name: sha_file(p) for p in OUT.iterdir() if p.name != "receipt.json"}))
    print(scores.query("view=='full' & rate==0")[["arm", "reference", "effect_pct", "group_lo", "group_hi"]]
          .round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("issue", "score"))
    configure()
    torch.set_num_threads(4)
    (issue if parser.parse_args().stage == "issue" else score)()
