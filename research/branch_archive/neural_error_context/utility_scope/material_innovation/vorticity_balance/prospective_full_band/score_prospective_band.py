"""Open and score true futures only after verifying the frozen forecast ledger."""

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acquire import fingerprint, save, take_source
from analyze_alignment import render
from fit_cylinder_state import verify_clock
from issue_prospective_band import ISSUE, paths, validate_issue
from kinematics_data import digest
from physical_metrics import rows
from register_prospective_band import HERE, LOCK, canon, collisions, fingerprints, references
from run_innovations import KEYS, read_json, write
from sampling_context.score_context import METRICS, boot, gain
from score_innovations import shared_clock
from train_spatial_band_motion import band_rows

OUT = HERE / "scores"
TARGET = HERE / "target.json"
GZIP = {"method": "gzip", "mtime": 0}
FILE = ["group", "file"]
LABELS = {"native": "Native DiPred", "simple_refit": "SimpleRes", "strong_direct": "Strong direct",
          "fit_blend": "Source-fitted mix", "low_only": "Matched low band", "strict_full": "Strict X-only",
          "full": "Full band"}
BAND_ARMS = ("native", "full", "low_only", "fit_blend", "strict_full", "shrink_detail", "history_linear_detail",
             "full_shift", "full_proxy")
DIAGNOSTICS = ("fluctuation", "target_fluctuation", "fluct_corr", "energy", "dot", "utility")


def acquire_targets(issued, target_path):
    registration = read_json(LOCK)
    expected = read_json(HERE / "observed_content.json")["observations"]
    if TARGET.exists():
        receipt = read_json(TARGET)
        assert receipt["file"] == target_path.name and receipt["tensor"] == digest(target_path)
        assert receipt["issue"] == digest(ISSUE) and receipt["freeze"] == digest(LOCK)
        return torch.load(target_path, map_location="cpu", weights_only=True), receipt
    history = references()
    previous = defaultdict(set)
    scores, hashes, audit, excluded = [], [], {}, []
    offset = 0
    for record in registration["source_data"]:
        name = record["file"]
        y, meta = take_source(record, "target")
        end = offset + len(y)
        prior = issued["rows"][offset:end]
        assert [{k: r[k] for k in m} for m, r in zip(meta, prior)] == meta
        xs = issued["x"][offset:end]
        assert [fingerprint(x) for x in xs] == expected[name]["windows"]
        observed_frames = set().union(*(fingerprints(x) for x in xs))
        truth_frames = set().union(*(fingerprints(x) for x in y))
        against_old = collisions(truth_frames, history)
        against_new = collisions(truth_frames | observed_frames, previous)
        clean = not any((against_old, against_new, expected[name]["against_old"],
                         expected[name]["against_earlier_new"]))
        if clean:
            for frame in truth_frames | observed_frames:
                previous[frame].add(canon(name))
        else:
            excluded.append(name)
        audit[name] = dict(target_against_old=against_old, input_or_target_against_earlier_unique=against_new,
                           distinct_target_frames=len(truth_frames), eligible_unique=clean)
        scores.append(y)
        hashes.extend(fingerprint(v) for v in y)
        offset = end
        print(name, "target scored for content", "eligible" if clean else "overlap sensitivity only", flush=True)
    payload = dict(y=torch.cat(scores), target_window_sha256=hashes)
    assert offset == len(issued["x"])
    verify_clock(pd.DataFrame(issued["rows"]), dict(x=issued["x"], y=payload["y"]))
    save(payload, target_path)
    receipt = dict(freeze=digest(LOCK), issue=digest(ISSUE), file=target_path.name, tensor=digest(target_path),
                   source_files=registration["source_files"], excluded_exact_content=excluded, audit=audit,
                   physical_shared_targets_per_pair=10, shared_observations_per_pair=10,
                   independent_confirmation_opened=0)
    write(TARGET, receipt)
    return payload, receipt


def measurements(issued, target):
    meta = [{k: r[k] for k in KEYS} for r in issued["rows"]]
    index = pd.DataFrame(meta)
    y = target["y"]
    measurements, bands = [], []
    for seed, learned in issued["predictions"].items():
        for arm, p in {**issued["shared"], **learned}.items():
            data = rows(meta, arm, p, y, learned["fit_blend"])
            measurements.extend(dict(r, seed=int(seed)) for r in data)
            if arm in BAND_ARMS:
                bands.append(band_rows(index, p, y, arm).assign(seed=int(seed)))
    leads = pd.DataFrame(measurements)
    key = [*KEYS, "arm", "seed"]
    assert not leads.duplicated([*key, "lead"]).any() and leads.groupby(key).lead.size().eq(20).all()
    return leads.assign(first=leads.mse.where(leads.lead.eq(1)), early5=leads.mse.where(leads.lead.le(5)),
                        late5=leads.mse.where(leads.lead.ge(16)), utility=2*leads["dot"]-leads.energy), pd.concat(bands)


def paired(frame, panel, scope, measures):
    result = []
    arm_list = sorted(set(frame.arm) - {"full"})
    for rate in (0, 1, 2):
        cut = frame if rate == 0 else frame[frame.rate.eq(rate)]
        for seed in (0, *sorted(frame.seed.unique())):
            subset = cut if seed == 0 else cut[cut.seed.eq(seed)]
            for metric in measures:
                table = subset.groupby([*FILE, "arm"])[metric].mean().unstack("arm")
                for other in arm_list:
                    pair = table[["full", other]].dropna()
                    assert len(pair) == subset.file.nunique()
                    result.append(dict(panel=panel, scope=scope, rate=rate, seed=seed, metric=metric,
                                       arm="full", reference=other, files_improved=int(pair.full.lt(pair[other]).sum()),
                                       **boot(pair, gain)))
    return result


def score():
    torch.set_num_threads(4)
    path, target_path = paths()
    issue = validate_issue(path)
    OUT.mkdir(exist_ok=True)
    # The issuance digest was verified above. This Torch version rejects float
    # metadata in its restricted unpickler, so load the locally produced cache.
    issued = torch.load(path, map_location="cpu", weights_only=False)
    target, identity = acquire_targets(issued, target_path)
    ledger = pd.DataFrame(issued["rows"]).assign(y_sha256=target["target_window_sha256"])
    ledger.to_csv(OUT / "verified_windows.csv", index=False)
    assert len(ledger) == issue["windows"] and ledger.file.nunique() == issue["files"]
    verify_clock(ledger, dict(x=issued["x"], y=target["y"]))
    lead, bands = measurements(issued, target)
    lead.to_csv(OUT / "physical_leads.csv.gz", index=False, compression=GZIP)
    bands.to_csv(OUT / "physical_band_leads.csv.gz", index=False, compression=GZIP)
    keys = [*FILE, "rate", "arm", "seed"]
    used_clock = shared_clock(lead)
    used_clock.groupby([*keys, "physical_lead"]).mse.mean().reset_index().to_csv(
        OUT / "common_clock.csv.gz", index=False, compression=GZIP)
    files = lead.groupby(keys)[list(METRICS+DIAGNOSTICS)].mean().reset_index()
    files.to_csv(OUT / "files.csv", index=False)
    band_files = bands.assign(high=bands[["horizontal", "vertical", "diagonal"]].sum(axis=1))
    band_files = band_files.groupby([*keys, "lag"])[["low", "high"]].mean().reset_index()
    comparisons = []
    curves = []
    for sensitivity in ("registered", "content_unique"):
        excluded = identity["excluded_exact_content"] if sensitivity == "content_unique" else []
        comparisons += paired(files[~files.file.isin(excluded)], sensitivity, "full_20", METRICS)
        comparisons += paired(used_clock[~used_clock.file.isin(excluded)], sensitivity, "same_10_targets", ("mse",))
        for lag, values in band_files[~band_files.file.isin(excluded)].groupby("lag"):
            comparisons += paired(values, sensitivity, f"haar_lag{lag}", ("low", "high"))
        g = lead[~lead.file.isin(excluded)].groupby([*FILE, "rate", "arm", "lead"]).mse.mean()
        curve = g.groupby(["rate", "arm", "lead"]).mean().reset_index()
        native = curve[curve.arm.eq("native")].set_index(["rate", "lead"]).mse
        curve["correction_pct"] = 100*(1-curve.mse/curve.set_index(["rate", "lead"]).index.map(native))
        curves.append(curve.assign(panel=sensitivity))
        for rate, frame in curve.groupby("rate"):
            render(frame.pivot(index="lead", columns="arm", values="mse"), LABELS, OUT / f"{sensitivity}_rate{rate}")
    pd.DataFrame(comparisons).to_csv(OUT / "paired.csv", index=False)
    pd.concat(curves, ignore_index=True).to_csv(OUT / "curves.csv", index=False)
    products = {p.name: digest(p) for p in sorted(OUT.iterdir()) if p.name != "receipt.json"}
    write(OUT / "receipt.json", dict(code=digest(Path(__file__)), issue=digest(ISSUE),
                                    target=digest(TARGET), products=products, retained_files=issue["files"],
                                    unique_files=issue["files"]-len(identity["excluded_exact_content"]),
                                    raw_leads=len(lead), native_denoises=issue["native_denoises"],
                                    strict_denoises=0, independent_confirmation_opened=0))
    print(len(lead), "physical lead rows from", issue["files"], "files", flush=True)


if __name__ == "__main__":
    score()
