"""Audit exact velocity content and summarize frozen physical validation by file."""

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acquire import fingerprint
from analyze_alignment import render
from data import CACHE as CYLINDER_CACHE, PANELS
from direction_data import ISSUED, get_scope, subsets
from issue_panel import CACHE as ACTIVITY_CACHE, RESULT as ACTIVITY_RESULT
from kinematics_data import digest
from motion_controls import SEEDS
from physical_metrics import rows
from readout_data import FIT, VALID
from run_transfer import BASE, CALIBRATED, HISTORY, cache_paths, read_json, validate_issue
from transfer_inventory import HERE, VORTICITY, write

ERRORS = ("mse", "first", "early5", "late5", "dynamic", "mean_field", "lag1", "lag4")
OTHER = ("fluctuation", "target_fluctuation", "fluct_corr", "energy", "dot", "utility")
FIGURES = {
    "native":"Native DiPred", "simple_refit":"SimpleRes refit", "prior_final":"Prior strong neural",
    "strong_direct":"Strong direct", "empirical":"Empirical combination", BASE:"Frozen spatial midpoint",
    CALIBRATED:"Frozen calibrated motion", "motion_support":"Raw motion", "motion_parallel":"Matched parallel",
    "motion_history_query":"Matched history query", "motion_zero_native":"Strict zero Native",
}
KEY = ["group", "file", "rate", "boundary", "arm", "seed"]


def sources():
    stamp = read_json(VORTICITY/"forecast/data_receipt.json")
    for part in PANELS:
        path = CYLINDER_CACHE / f"{part}.pt"
        identity = stamp["roles"][part]["cache_sha"]
        assert digest(path) == identity
        data = torch.load(path, map_location="cpu", weights_only=False)
        yield f"cylinder_{part}", identity, data["fields"], data["records"], range(len(data["records"]))
        del data
    for part in (*FIT, *VALID, "activity"):
        if part == "activity":
            receipt = read_json(ACTIVITY_RESULT/"issue.json")
            path = ACTIVITY_CACHE / receipt["cache"]
            identity = receipt["cache_sha"]
            assert digest(path) == identity
            data = torch.load(path, map_location="cpu", weights_only=False)
            selected, metadata = range(len(data["rows"])), data["rows"]
        else:
            receipt, _ = get_scope(part)
            path = ISSUED / receipt["cache"]
            identity = receipt["sha"]
            assert digest(path) == identity
            data = torch.load(path, map_location="cpu", weights_only=False)
            selected, metadata = subsets(data, part), data["meta"]
        yield part, identity, data, metadata, selected
        del data


def content_audit(issued, target):
    tags, windows, prior, found = defaultdict(set), defaultdict(set), {}, set()
    for i, m in enumerate(issued["rows"]):
        for side, v in (("x", issued["x"][i]), ("y", target["y"][i])):
            for frame in v.transpose(0, 1):
                tags[fingerprint(frame)].add(m["file"])
            windows[fingerprint(v)].add(m["file"])
    for level, library in (("field", tags), ("whole_window", windows)):
        for tag, names in library.items():
            for a in names:
                for b in names-{a}:
                    found.add((a, "new_settings", b, level, "", tag))
    for scope, identity, fields, metadata, selection in sources():
        count = 0
        for index in selection:
            label = metadata[index]["file"]
            for side in ("x", "y"):
                v = fields[side][index]
                full = fingerprint(v)
                for name in windows.get(full, ()):
                    found.add((name, scope, label, "whole_window", side, full))
                for frame in v.transpose(0, 1):
                    tag = fingerprint(frame)
                    for name in tags.get(tag, ()):
                        found.add((name, scope, label, "field", side, tag))
                    count += 1
        prior[scope] = dict(cache_sha256=identity, projected_frames=count)
        print(scope, count, "prior projected frames checked", flush=True)
    out = pd.DataFrame(sorted(found), columns=["file","other_scope","other_file","level","other_side","sha256"])
    out.to_csv(HERE/"content_matches.csv",index=False)
    write(HERE/"content_audit.json", dict(previous=prior, candidate_projected_fields=len(tags),
         candidate_projected_windows=len(windows), matches=len(out), affected_files=sorted(set(out.file)),
         zero_duplicates_implies="no exact match in the audited projection archives",
         undisclosed_pretraining_audited=False))
    return set(out.file)


def raw_scores(issued, target):
    bank = issued["prediction"]
    scored = []
    for tag, v in bank.items():
        arm, _, seed = tag.partition("__")
        center = bank[HISTORY if arm=="motion_zero_native" else BASE]
        point = rows(issued["rows"], arm, v, target["y"], center)
        scored.extend(dict(a, seed=int(seed or 0), utility=2*a["dot"]-a["energy"]) for a in point)
    result = pd.DataFrame(scored)
    assert result.groupby(KEY).lead.nunique().eq(20).all()
    assert not result.duplicated([*KEY, "lead"]).any()
    assert np.isfinite(result[["mse", "dynamic", *OTHER]]).all().all()
    result.to_csv(HERE/"physical_leads.csv.gz", index=False, compression={"method":"gzip","mtime":0})
    return result.assign(first=result.mse.where(result.lead.eq(1)),
                         early5=result.mse.where(result.lead.le(5)), late5=result.mse.where(result.lead.ge(16)))


def paired_values(frame, arm, ref, metric, scope, seed):
    file = frame.groupby(["group", "file", "arm"])[metric].mean().unstack("arm")[[arm,ref]].dropna()
    if file.empty:
        return None
    unit = file[[arm,ref]].to_numpy()
    denom = unit[:,1].mean()
    if not denom > 0:
        return None
    rng = np.random.default_rng(210)
    boot = unit[rng.integers(len(unit),size=(4000,len(unit)))].mean(1)
    boot = boot[boot[:,1]>0]
    group_sum = file.groupby(level="group").sum().to_numpy()
    group_count = len(group_sum)
    group_idx = rng.integers(group_count,size=(4000,group_count))
    group_boot = group_sum[group_idx].sum(1)
    group_boot = group_boot[group_boot[:,1]>0]
    gain = 100*(1-unit[:,0].mean()/denom)
    lo,hi = np.quantile(100*(1-boot[:,0]/boot[:,1]), [.025,.975])
    gl,gh = np.quantile(100*(1-group_boot[:,0]/group_boot[:,1]), [.025,.975])
    return dict(scope=scope, seed=seed, arm=arm, reference=ref, metric=metric, files=len(unit),
                reynolds_groups=group_count, candidate_absolute=unit[:,0].mean(), reference_absolute=denom,
                gain_pct=gain, file_lo=lo, file_hi=hi, reynolds_lo=gl, reynolds_hi=gh,
                candidate_wins=int((unit[:,0]<unit[:,1]).sum()))


def summarize(raw, excluded):
    per_file = raw.groupby(["group","file","rate","arm","seed"])[list(ERRORS+OTHER)].mean().reset_index()
    per_file.to_csv(HERE/"files_by_seed.csv",index=False)
    common = raw.loc[(raw.rate.eq(1)&raw.lead.mod(2).eq(0)) | (raw.rate.eq(2)&raw.lead.le(10))].copy()
    common["physical_lead"] = np.where(common.rate.eq(1),common.lead//2,common.lead)
    common.groupby(KEY+["physical_lead"]).mse.mean().reset_index().to_csv(HERE/"common_clock.csv",index=False)
    readout = []
    subsets = [("all", per_file, ERRORS)]
    subsets += [(f"rate{rate}",r,ERRORS) for rate,r in per_file.groupby("rate")]
    subsets += [(f"clock_rate{rate}",r,("mse",)) for rate,r in common.groupby("rate")]
    subsets += [(f"without_re{g}",per_file[per_file.group.ne(g)],("mse","first"))
                for g in sorted(per_file.group.unique())]
    if excluded:
        subsets.append(("exact_content_disjoint",per_file.loc[~per_file.file.isin(excluded)],ERRORS))
    compare = [(CALIBRATED,r) for r in sorted(set(raw.arm)-{CALIBRATED})]
    compare += [("motion_support",r) for r in (BASE,"motion_parallel","motion_zero_native","motion_history_query")]
    for scope, part, metrics in subsets:
        if part.empty:
            continue
        for seed in (0,*SEEDS) if scope in ("all","rate1","rate2") else (0,):
            active = part if seed==0 else part.loc[part.seed.isin((0,seed))]
            for arm, ref in compare:
                for metric in metrics:
                    result = paired_values(active,arm,ref,metric,scope,seed)
                    if result:
                        readout.append(result)
    pd.DataFrame(readout).to_csv(HERE/"paired.csv",index=False)
    curve = raw.groupby(["file","rate","arm","lead"]).mse.mean().groupby(["rate","arm","lead"]).mean().reset_index()
    curve.to_csv(HERE/"curves.csv",index=False)
    plot_dir = HERE/"figures"
    plot_dir.mkdir(exist_ok=True)
    for rate, v in curve.groupby("rate"):
        render(v.pivot(index="lead",columns="arm",values="mse"),FIGURES,plot_dir/f"rate{rate}")
    return len(curve)


def main():
    file, future = cache_paths()
    issue = validate_issue(file)
    target = read_json(HERE/"target.json")
    assert target["issued_sha256"] == issue["issued_sha256"] and target["target_sha256"] == digest(future)
    torch.set_num_threads(4)
    # Both local caches were verified against their issuance receipts above.
    issued = torch.load(file,map_location="cpu",weights_only=False)
    truth = torch.load(future,map_location="cpu",weights_only=False)
    overlap = content_audit(issued,truth)
    raw = raw_scores(issued,truth)
    n = summarize(raw,overlap)
    outputs = ("physical_leads.csv.gz","files_by_seed.csv","common_clock.csv","paired.csv","curves.csv",
               "content_matches.csv","content_audit.json",
               *(str(p.relative_to(HERE)) for p in sorted((HERE/"figures").glob("*.png"))))
    write(HERE/"score.json",dict(issue_receipt_sha256=digest(HERE/"issue.json"),
         target_receipt_sha256=digest(HERE/"target.json"), score_code_sha256=digest(Path(__file__)),
         produced={name:digest(HERE/name) for name in outputs}, physical_leads=len(raw), curve_rows=n,
         seeds=list(SEEDS), files=issue["files"], windows=issue["windows"],
         exact_duplicate_files=sorted(overlap), native_denoises=issue["native_denoises"],
         statistical_unit="original file; grouped by Reynolds number in a sensitivity bootstrap",
         independent_confirmation_files_opened=0))
    print(len(raw), "raw per-seed, per-method physical lead scores", flush=True)


if __name__ == "__main__":
    main()
