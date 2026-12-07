"""Issue then score the previously used RealPDE measured counterpart of the numerical panel."""

import argparse
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from PIL import Image
import torch

from acquire import fingerprint, save, take_source
from acquire_poitiers import CACHE, HERE, sha_file, write
from analyze_alignment import render
from fit_cylinder_state import verify_clock
from issue_cylinder_state import TIMES
from issue_external import ExternalForecaster
from register_modality import REGISTER, register
from register_prospective_band import collisions, fingerprints
from run_innovations import read_json
from score_external import DISPLAY, GZIP, METRICS, compare, measurements
from score_innovations import shared_clock
from train_prefix import configure

OUT = HERE / "modality_scores"
ISSUE = HERE / "modality_issue.json"
TARGET = HERE / "modality_target.json"
LEDGER = HERE / "modality_issued.csv"


def paths():
    prefix = sha_file(REGISTER)[:20]
    return CACHE/f"modality-{prefix}-issued.pt", CACHE/f"modality-{prefix}-target.pt"


def validate(archive):
    bound = read_json(ISSUE)
    assert bound["register"] == sha_file(REGISTER) and bound["code"] == sha_file(Path(__file__))
    assert bound["tensor"] == sha_file(archive) and bound["issued_csv"] == sha_file(LEDGER)
    assert bound["native_steps"] == TIMES and bound["native_denoises"] == 4*bound["windows"]
    assert bound["target_values_read"] == 0
    return bound


def collate(data, positions):
    keys = data[1].keys()
    return {k: torch.cat([data[1][k], data[2][k]])[positions] for k in keys}


def issue():
    cohort = register()
    observed, target = paths()
    if ISSUE.exists():
        validate(observed)
        return
    assert not target.exists()
    configure()
    tool = ExternalForecaster()
    history = defaultdict(set)
    rows, xs, refs, seeds = [], [], [], []
    for record in cohort["original_records"]:
        x, md = take_source(record, "observed")
        reference, models = {}, {}
        for rate in (1,2):
            selection = [j for j, r in enumerate(md) if r["rate"] == rate]
            start = perf_counter()
            common, reads, timing = tool(x[selection].cuda(), rate)
            torch.cuda.synchronize()
            elapsed = (perf_counter()-start)*1000
            reference[rate] = common
            models[rate] = reads
            for i, k in enumerate(selection):
                r = md[k]
                xi = x[k]
                known = fingerprints(xi)
                overlap = {a:b for a,b in collisions(known,history).items() if a != r["file"]}
                for frame in known:
                    history[frame].add(r["file"])
                r.update(case=str(record["group"]), actual_dt_s=r["dt"], source_equivalent_dt_s=r["dt"],
                         observation_sha256=fingerprint(xi), native_sha256=fingerprint(common["native"][i]),
                         other_measured_overlap=bool(overlap), batch_ms=elapsed, **timing)
        order = torch.tensor([0,2,1,3])
        refs.append(collate(reference,order))
        seeds.append({s: collate({1:models[1][s],2:models[2][s]},order) for s in models[1]})
        rows.extend(md)
        xs.append(x)
        print(record["file"], "issued in both physical cadences", flush=True)
    reference = {k:torch.cat([p[k] for p in refs]) for k in refs[0]}
    model = {s:{k:torch.cat([m[s][k] for m in seeds]) for k in seeds[0][s]} for s in seeds[0]}
    assert [fingerprint(y) for y in reference["native"]] == [r["native_sha256"] for r in rows]
    save(dict(x=torch.cat(xs), shared=reference, pred=model, rows=rows), observed)
    pd.DataFrame(rows).to_csv(LEDGER,index=False)
    write(ISSUE,dict(code=sha_file(Path(__file__)),register=sha_file(REGISTER),tensor=sha_file(observed),
                     issued_csv=sha_file(LEDGER),native_steps=TIMES,native_denoises=4*len(rows),windows=len(rows),
                     files=cohort["files"],strict_denoises=0,target_values_read=0))


def targets(config, obs, path):
    if TARGET.exists():
        claim = read_json(TARGET)
        assert claim["tensor"] == sha_file(path) and claim["issue"] == sha_file(ISSUE)
        return torch.load(path,map_location="cpu",weights_only=True)["y"], claim
    table = []
    partitions = []
    earlier = defaultdict(set)
    for file in config["original_records"]:
        z, meta = take_source(file,"target")
        j = len(table)
        expected = obs["rows"][j:j+len(z)]
        assert [{k:r[k] for k in p} for p,r in zip(meta,expected)] == meta
        for future, row, prior, context in zip(z, meta, expected, obs["x"][j:j+len(z)]):
            content = fingerprints(future) | fingerprints(context)
            shared = {name:n for name,n in collisions(content,earlier).items() if name!=row["file"]}
            for tag in content:
                earlier[tag].add(row["file"])
            table.append(dict(row, future_sha256=fingerprint(future),
                              exact_other_original=bool(shared or prior["other_measured_overlap"])))
        partitions.append(z)
    y = torch.cat(partitions)
    assert len(table) == len(obs["rows"])
    verify_clock(pd.DataFrame(obs["rows"]),dict(x=obs["x"],y=y))
    save(dict(y=y),path)
    claim = dict(issue=sha_file(ISSUE),tensor=sha_file(path),windows=len(y),targets=table)
    write(TARGET,claim)
    return y, claim


def score():
    torch.set_num_threads(4)
    binding = register()
    observed,target = paths()
    proof = validate(observed)
    obs = torch.load(observed,map_location="cpu",weights_only=False)
    y, receipt = targets(binding,obs,target)
    full_area = torch.ones((len(y), *tuple(y.shape[2:])),dtype=torch.bool)
    raw = []
    rate = {(r["file"],r["origin"]):r["rate"] for r in obs["rows"]}
    assert len(rate) == len(y), "rate-specific origins collide for this data"
    for seed, p in obs["pred"].items():
        for label,pred in {**obs["shared"],**p}.items():
            raw.extend(measurements(obs["rows"],label,seed,pred,y,full_area))
    leads = pd.DataFrame(raw)
    leads["rate"] = leads.set_index(["file","origin"]).index.map(rate)
    assert leads.rate.isin((1,2)).all()
    assert not leads.duplicated(["file","origin","rate","seed","arm","lead"]).any()
    OUT.mkdir(exist_ok=True)
    leads.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    results = []
    keys = ["group","file","arm","seed"]
    m = leads.assign(first=leads.mse.where(leads.lead.eq(1)),early5=leads.mse.where(leads.lead.le(5)),
                     late5=leads.mse.where(leads.lead.ge(16)))
    common = shared_clock(leads)
    common.groupby([*keys,"rate","physical_lead"]).mse.mean().reset_index().to_csv(OUT/"common_clock.csv.gz",index=False,compression=GZIP)
    m.groupby([*keys,"rate"])[list(METRICS)].mean().reset_index().to_csv(OUT/"files.csv",index=False)
    for rate_code in (0,1,2):
        whole = m if rate_code == 0 else m[m.rate.eq(rate_code)]
        results.append(compare(whole).assign(regime="all_20",rate=rate_code))
        same = common if rate_code == 0 else common[common.rate.eq(rate_code)]
        same = same.assign(first=same.mse,early5=same.mse,late5=same.mse)
        results.append(compare(same).query('metric == "mse"').assign(regime="same_10_targets",rate=rate_code))
    pd.concat(results,ignore_index=True).to_csv(OUT/"paired.csv",index=False)

    curves = leads.groupby(["rate","file","arm","lead"]).mse.mean().groupby(level=["rate","arm","lead"]).mean().reset_index()
    curves.to_csv(OUT/"curves.csv",index=False)
    for rate_code, first in curves.groupby("rate"):
        render(first.pivot(index="lead",columns="arm",values="mse"),DISPLAY,OUT/f"measured_rate{rate_code}")
    pngs = list(OUT.glob("*.png"))
    assert len(pngs) == 4 and all(Image.open(path).size == (1500,600) for path in pngs)
    write(OUT/"receipt.json",dict(code=sha_file(Path(__file__)),issue=sha_file(ISSUE),target=sha_file(TARGET),
           native_denoises=proof["native_denoises"],windows=proof["windows"],files=proof["files"],lead_rows=len(leads),
           previously_used_data=True,exact_other_original_overlap=sum(r["exact_other_original"] for r in receipt["targets"]),
           products={p.name:sha_file(p) for p in OUT.iterdir() if p.name!="receipt.json"}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("issue","score"))
    (issue if p.parse_args().stage == "issue" else score)()
