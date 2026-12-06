"""Compare frozen forecasts by original trajectory and audit exact content overlap."""

import json
from collections import defaultdict

import numpy as np
import pandas as pd
import torch

from acquire import HERE, SEEDS, fingerprint, paths, writes
from analyze_alignment import paired, render
from direction_data import ISSUED, get_scope, subsets
from fit_material import LABELS, base_key
from issue_panel import CACHE as ACTIVITY_CACHE, RESULT as ACTIVITY_RESULT
from kinematics_data import digest
from material import ANCHOR
from physical_metrics import rows
from readout_data import FIT, VALID

KEYS = ["panel", "file", "group", "rate", "boundary", "arm"]
MEASURES = ("mse","dynamic","mean_field","lag1","lag4","first","early5","late5","fluct_corr","fluctuation","energy","dot")
HEAD = "native_material"


def hashes(series):
    return [fingerprint(v) for v in series.transpose(0, 1)]


def overlap(issued, target):
    candidate = defaultdict(set)
    windows = {}
    for row,x,y in zip(issued["rows"],issued["x"],target["y"]):
        file = row["file"]
        for kind, data in (("x",x),("y",y)):
            for tag in hashes(data):
                candidate[tag].add(file)
            windows[fingerprint(data)] = (file,kind)
    found = []
    lineage = {}
    for role in (*FIT, *VALID, "activity"):
        if role != "activity":
            receipt, source = get_scope(role)
            path = ISSUED / receipt["cache"]
            data = torch.load(path, map_location="cpu", weights_only=False)
            selected = subsets(data, role)
            meta = [data["meta"][i] for i in selected]
            source_identity = receipt["sha"]
        else:
            receipt = json.loads((ACTIVITY_RESULT / "issue.json").read_text())
            path = ACTIVITY_CACHE / receipt["cache"]
            data = torch.load(path, map_location="cpu", weights_only=False)
            meta = data["rows"]
            selected = range(len(meta))
            source_identity = receipt["cache_sha"]
        assert digest(path) == source_identity
        count = 0
        for case, i in zip(meta, selected):
            for kind in ("x","y"):
                value = data[kind][i]
                whole = fingerprint(value)
                group = case["file"]
                if whole in windows:
                    file, component = windows[whole]
                    found.append((file, role, group, "whole_window", kind, component, whole))
                for tag in hashes(value):
                    count += 1
                    for file in candidate.get(tag, ()):
                        found.append((file, role, group, "field", kind, "", tag))
        lineage[role] = dict(cache_sha=source_identity, scanned_fields=count)
        del data
    for tag, files in candidate.items():
        if len(files) > 1:
            for file in files:
                for other in files - {file}:
                    found.append((file, "extension", other, "field", "", "", tag))
    conflict = pd.DataFrame(found,columns=("extension_file","previous_role","other_file","granularity",
                                          "previous_side","extension_side","sha256")).drop_duplicates()
    conflict.to_csv(HERE/"content_matches.csv", index=False)
    writes(HERE/"content_audit.json",dict(previous_windows=lineage,unique_extension_frames=len(candidate),
        extension_window_fingerprints=len(windows),matches=len(conflict),
        exact_matches_only=True,official_pretraining_windows_unknown=True))
    return set(conflict.extension_file)


def forecasts(issued,target):
    y = target["y"]
    meta = issued["rows"]
    assert torch.equal(y[::2,:,1::2],y[1::2,:,:10])
    previous = issued["prediction"][ANCHOR]
    evidence = []
    for key,field in issued["prediction"].items():
        bits = key.split("__",1)
        seed = int(bits[1]) if len(bits)==2 else 0
        arm = bits[0]
        baseline = issued["prediction"][base_key(arm)] if seed else previous
        result = rows(meta,arm,field,y,baseline)
        evidence.extend(dict(v,seed=seed) for v in result)
    raw = pd.DataFrame(evidence)
    assert raw.groupby(["file","rate","origin","arm","seed"]).lead.nunique().eq(20).all()
    assert np.isfinite(raw[["mse","dynamic","mean_field","lag1","lag4","energy","dot"]]).all().all()
    return raw


def gain_table(p, ids, name, metrics):
    out = []
    blocks = [((),p)] if not ids else p.groupby(ids)
    original_alias = p.columns
    assert set(("file","rate","arm","role","domain")).issubset(original_alias)
    for key,block in blocks:
        if not isinstance(key,tuple):
            key = (key,)
        for reference,g in [(ref,block[block.arm.isin((HEAD,ref))]) for ref in sorted(set(block.arm)-{HEAD})]:
            for m in metrics:
                score = paired(g,m,"arm",HEAD,reference)
                if not score:
                    continue
                v = g.groupby(["file","arm"])[m].mean().unstack("arm").dropna()
                ratio = 100*(1-v[HEAD]/v[reference])
                out.append(dict(zip(ids,key),comparison=name,reference=reference,metric=m,**score,
                                positive_files=int(ratio.gt(0).sum()),median_file_gain=float(ratio.median()),
                                candidate_absolute=float(v[HEAD].mean()), reference_absolute=float(v[reference].mean())))
    return out


def score(raw, overlaps):
    raw.to_csv(HERE/"physical_leads.csv.gz",index=False)
    raw["first"] = raw.mse.where(raw.lead.eq(1))
    raw["early5"] = raw.mse.where(raw.lead.le(5))
    raw["late5"] = raw.mse.where(raw.lead.ge(16))
    common_id = ["role","domain",*KEYS]
    per_window = raw.groupby([*common_id,"seed"])[list(MEASURES)].mean().reset_index()
    point = per_window.groupby(common_id)[list(MEASURES)].mean().reset_index()
    point.to_csv(HERE/"window_seed_mean.csv",index=False)
    window_metrics = ("mse","dynamic","mean_field","lag1","lag4","first","early5","late5")
    files = point.groupby([k for k in common_id if k!="boundary"])[list(MEASURES)].mean().reset_index()
    files.to_csv(HERE/"files.csv",index=False)
    results = gain_table(files, [], "all_files", window_metrics)
    results += gain_table(files,["rate"],"native_rates",window_metrics)
    results += gain_table(files,["panel"],"registered_panels",window_metrics)
    results += gain_table(files,["group"],"reynolds_groups",window_metrics)
    register = HERE.parents[2]
    fit_groups = {int(v["file"].split("_")[0]) for v in json.loads(
        (register/"sim_fit_lineage.json").read_text())["files"]
        if v["domain"]=="numerical_controlled_cylinder" and v["unique"]}
    dev_groups = {int(v["file"].split("_")[0]) for v in json.loads(
        (register/"sim_validation_lineage.json").read_text())["files"]
        if v["domain"]=="numerical_controlled_cylinder" and v["unique"]}
    assert fit_groups.isdisjoint(dev_groups) and set(files.group) <= fit_groups | dev_groups
    grouped = files.assign(earlier_group=np.where(files.group.isin(fit_groups),"source_fit","source_development"))
    results += gain_table(grouped,["earlier_group"],"earlier_reynolds_exposure",window_metrics)
    results += gain_table(point.assign(regime=np.where(point.boundary.eq(38),"early","late")),
                          ["regime"],"registered_origins",window_metrics)
    if overlaps:
        unique=files[~files.file.isin(overlaps)]
        if unique.file.nunique()>0:
            results += gain_table(unique,[],"no_exact_prior_content",window_metrics)
    for group in sorted(files.group.unique()):
        results += gain_table(files.loc[files.group.ne(group)].assign(excluded_group=group),
                              ["excluded_group"],"leave_one_reynolds_out",("mse",))
    for seed in SEEDS:
        v = per_window[per_window.seed.isin((0,seed))]
        results += gain_table(v.assign(seed_pair=seed),["seed_pair"],"seed_sensitivity",("mse","dynamic"))
    common = raw[(raw.rate.eq(1)&raw.lead.mod(2).eq(0)) | (raw.rate.eq(2)&raw.lead.le(10))]
    common = common.assign(physical_lead=np.where(common.rate.eq(1),common.lead//2,common.lead))
    selected = common.groupby(common_id+["physical_lead"]).mse.mean().reset_index()
    selected.to_csv(HERE/"clock_leads.csv",index=False)
    results += gain_table(selected,["rate"],"equal_physical_times",("mse",))
    pd.DataFrame(results).to_csv(HERE/"paired.csv",index=False)
    key = ["file","rate","arm","lead"]
    fields = raw.groupby(key).mse.mean().reset_index()
    curve = fields.groupby(["rate","arm","lead"]).mse.mean().reset_index()
    curve.to_csv(HERE/"curves.csv",index=False)
    labels = ["native","simple_refit","prior_final","strong_state_history","ordinary_logit",
              HEAD,"native_parallel","native_fixed","history_standalone"]
    for rate,g in curve.groupby("rate"):
        m = g.pivot(index="lead",columns="arm",values="mse")
        render(m,{k: LABELS[k] for k in labels},HERE/f"controlled_transfer_rate{rate}")


def main():
    issued_path,target_path = paths()
    i = json.loads((HERE/"issue.json").read_text())
    t = json.loads((HERE/"target.json").read_text())
    assert i["issued_sha256"] == t["issued_sha256"] == digest(issued_path)
    assert t["target_sha256"] == digest(target_path)
    issued = torch.load(issued_path,map_location="cpu",weights_only=False)
    target = torch.load(target_path,map_location="cpu",weights_only=False)
    assert i["native_calls"] == 4*len(issued["rows"]) and len(issued["rows"]) == len(target["rows"]) == 36
    for x,y in zip(issued["rows"],target["rows"]):
        assert (x["file"],x["origin"],x["rate"]) == (y["file"],y["origin"],y["rate"])
    raw = forecasts(issued,target)
    matches = overlap(issued,target)
    score(raw,matches)
    writes(HERE/"results_receipt.json",dict(code=digest(HERE/"analyse.py"),frozen=digest(HERE/"freeze.json"),
        first_issue=i["issued_sha256"],targets=t["target_sha256"],raw_rows=len(raw),
        completely_new_exact_content_files=9-len(matches),original_files=9,native_calls=i["native_calls"],
        no_target_use_in_model_update=True,confirmation_files_opened=0))
    print("Verified",len(raw),"physical lead scores on nine same-facility files.",flush=True)


if __name__ == "__main__":
    main()
