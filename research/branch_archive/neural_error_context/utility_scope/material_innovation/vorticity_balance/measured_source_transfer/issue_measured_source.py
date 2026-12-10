"""Register, issue and deduplicate a previously used real controlled-cylinder source pool."""

import argparse
import ast
import inspect
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

from acquire import CACHE, fingerprint, save, take_source
from acquire_poitiers import sha_file, write
from error_transfer.data import RAW
from fit_smoother import targets
from issue_prospective_band import Forecaster, TIMES
from measured_replay import EXPANDED, cache, observations
from observed_balance import grid
from register_prospective_band import CAMP, COHORTS, canon, fingerprints, metarows
from run_innovations import read_json
from state_data import CHECKPOINT
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
LOCK = ROOT / "registration.json"
ISSUE = ROOT / "source_issue.json"
TARGET = ROOT / "source_target.json"
ENDPOINTS = (38, 956)
SEEDS = (42, 7, 109)
# Initial source-only issuance used the same registration and forecasting code.
ISSUED_READER = "66697fb8a49dd0268dc5d8d15308c64bddb7839365eaf16a52a536f94b0c9333"
LEGACY = CAMP / "utility_scope/revision_risk/records/fit_inventory.csv"


def reserved_names():
    v4 = CAMP.parent / "transferable_residuals"
    paths = (CAMP/"reservation.json", COHORTS/"reservation.json", COHORTS/"realpde_remaining_reservation.json",
             v4/"confirm_cache.json", v4/"reserve_cache.json")
    marked = {}
    names = set()
    for p in paths:
        if not p.exists():
            continue
        blob = read_json(p)
        items = list(blob.get("records", []))
        items.extend(r for rows in blob.get("panels", {}).values() if isinstance(rows,list) for r in rows)
        for row in items:
            if not isinstance(row, dict) or not isinstance(row.get("file"), str):
                continue
            direct = row.get("domain") in ("real_controlled_cylinder", "controlled_cylinder")
            physical = row.get("geometry") == "controlled_cylinder" and row.get("modality") == "real"
            if direct or physical:
                names.add(canon(row["file"]))
        marked[f"{p.parent.name}/{p.name}"] = sha_file(p)
    return names, marked


def legacy_clocks():
    records = pd.read_csv(LEGACY)
    found = []
    for name in sorted(records.file.unique()):
        with h5py.File(RAW/name, "r") as data:
            t = data["t"][...].astype(float)
            dt = np.diff(t)
            assert len(t) == data["u"].shape[0] and len(t) == data["v"].shape[0]
            found.append(dict(file=name, frames=len(t), dt_s=float(np.mean(dt)),
                              max_deviation_s=float(np.max(np.abs(dt - dt.mean()))),
                              metadata_scenario="foil", time_sha256=fingerprint(torch.from_numpy(t))))
    fn = ROOT/"legacy_foil_clocks.csv"
    candidate = pd.DataFrame(found).to_csv(index=False)
    if fn.exists():
        assert fn.read_text() == candidate
    else:
        fn.write_text(candidate)
    return sha_file(fn)


def register():
    old = ROOT.parent/"independent_cylinder"/"modality_registration.json"
    opened = EXPANDED/"registration.json"
    forbidden, pins = reserved_names()
    all_eval = read_json(old)["original_records"] + read_json(opened)["source"]
    forbidden.update(canon(v["file"]) for v in all_eval)
    path = COHORTS/"catalog.csv"
    catalog = pd.read_csv(path).query("domain=='real_controlled_cylinder'")
    allowed = catalog[catalog.official.eq("['remain']") &
                      catalog.previous_scored_or_training_roles.map(lambda s: bool(ast.literal_eval(s)))]
    allowed = allowed[~allowed.file.map(canon).isin(forbidden)]
    candidate = allowed.copy()
    candidate["frequency"] = candidate.file.map(lambda s: float(Path(s).stem.split("_")[-1]))
    evidence = dict(code=sha_file(__file__), protocol=sha_file(ROOT/"SOURCE_PROTOCOL.md"), inventory=sha_file(path),
                    reader=sha_file(inspect.getfile(take_source)), anchor_model=sha_file(inspect.getfile(Forecaster)),
                    native_checkpoint=sha_file(CHECKPOINT), observe=sha_file(old), expanded=sha_file(opened),
                    legacy_clocks=legacy_clocks(), reservations=pins,
                    sealed_alias_count=len(forbidden), endpoints=list(ENDPOINTS), native_steps=list(TIMES),
                    new_confirmation_opened=0, selection_rule="minimum, middle-lower, maximum frequency of each eligible group")
    if LOCK.exists():
        prior = read_json(LOCK)
        if prior["binding"]["code"] == ISSUED_READER:
            evidence["code"] = ISSUED_READER
        assert prior["binding"] == evidence
        return prior
    actual = metarows("controlled_cylinder", "real")
    selected, cells = [], []
    for j, (g, chosen) in enumerate(candidate.groupby("group")):
        files = []
        for row in chosen.sort_values("frequency").itertuples(index=False):
            record = actual[canon(row.file)]
            if (not record["regular"] or abs(record["dt"]-.02) >= 2e-5 or
                record["dims"][1:] not in ([64,128],[128,256]) or record["available_frames"] <= ENDPOINTS[-1]+40):
                continue
            check = grid(record)
            files.append(dict(record, panel="measured_train_expansion", ends=list(ENDPOINTS), frequency=row.frequency,
                              previous_use=ast.literal_eval(row.previous_scored_or_training_roles), coordinate_audit=check))
        assert len(files) >= 3, (g, len(files))
        chosen = [files[k] for k in (0, (len(files)-1)//2, len(files)-1)]
        selected.extend(chosen)
        cells.append(dict(group=int(g), eligible=len(files), selected=[r["file"] for r in chosen]))
    assert len(selected) == 30 and len({canon(r["file"]) for r in selected}) == len(selected)
    assert not {canon(r["file"]) for r in selected} & forbidden
    registration = dict(binding=evidence, cases=selected, counts=cells, raw_source_groups=len(cells),
                        eligible=sum(v["eligible"] for v in cells), target_values_read=0, velocity_values_read=0)
    write(LOCK, registration)
    print("registered", len(selected), "measured original training trajectories", flush=True)
    return registration


def issue():
    locked = register()
    prefix = sha_file(LOCK)[:20]
    out = CACHE/f"dipred-measured-training-{prefix}-issued.pt"
    if ISSUE.exists():
        entry = read_json(ISSUE)
        assert entry["cache_sha256"] == sha_file(out) and entry["registration"] == sha_file(LOCK)
        return
    assert not TARGET.exists()
    configure()
    torch.set_num_threads(4)
    previous, _ = observations()
    known = set.union(*(fingerprints(x) for p in previous.values() for x in p["x"]))
    packets, records = [], []
    for case in locked["cases"]:
        past, meta = take_source(case, "observed")
        codes = set.union(*(fingerprints(t) for t in past))
        assert not (codes & known), (case["file"], "observed velocity matches a prior scored or admitted trajectory")
        known.update(codes)
        packets.append(past)
        records.extend(meta)
    windows = torch.cat(packets).contiguous()
    columns = pd.DataFrame(records)
    assert len(windows)==len(columns)==120
    assert columns.groupby(["file","boundary"]).rate.nunique().eq(2).all()
    engine = Forecaster()
    fields = {}
    issue_rows = [None]*len(windows)
    for rate, group in columns.groupby("rate"):
        for start in range(0, len(group), 4):
            ids = group.index.tolist()[start:start+4]
            shared, forecast = engine(windows[ids].cuda(), int(rate))
            assert engine.spatial.engine.steps == TIMES and engine.spatial.engine.reference.denoises == 4*len(ids)
            result = {k: shared[k] for k in ("native","simple_refit","strong_direct","strong_state_history",
                                             "ordinary_ridge","empirical","fforma6")}
            result["full_ensemble"] = torch.stack([forecast[str(s)]["full"] for s in SEEDS]).mean(0)
            result["strict_full_ensemble"] = torch.stack([forecast[str(s)]["strict_full"] for s in SEEDS]).mean(0)
            for name,value in result.items():
                bucket=fields.setdefault(name,torch.empty_like(windows))
                bucket[ids]=value.cpu()
            for idx in ids:
                issue_rows[idx] = dict(records[idx], observed_sha=fingerprint(windows[idx]), native_calls=4)
            print(rate,start+len(ids),"source windows issued",flush=True)
    assert all(x is not None for x in issue_rows)
    save(dict(x=windows, refs=fields, rows=records),out)
    tab=ROOT/"source_issue.csv"
    pd.DataFrame(issue_rows).to_csv(tab,index=False)
    write(ISSUE,dict(registration=sha_file(LOCK),cache=out.name,cache_sha256=sha_file(out),
          native_denoises=len(windows)*4,target_values_read=0,new_confirmation_opened=0,
          products={tab.name:sha_file(tab)}))


def target():
    locked=read_json(LOCK)
    issued=read_json(ISSUE)
    obs=CACHE/issued["cache"]
    assert issued["registration"]==sha_file(LOCK) and issued["cache_sha256"]==sha_file(obs)
    if TARGET.exists():
        read=read_json(TARGET)
        assert read["issue"]==sha_file(ISSUE) and read["cache_sha256"]==sha_file(CACHE/read["cache"])
        return
    previous, identities = observations()
    y0, old_y_receipt = targets("measured")
    y1, new_y_receipt = cache(EXPANDED, "target.json")
    old = set.union(*(fingerprints(x) for p in previous.values() for x in p["x"]))
    old.update(set.union(*(fingerprints(t) for y in (y0,y1["y"]) for t in y)))
    history = torch.load(obs,map_location="cpu",weights_only=False)
    values, records, cases = [], [], []
    for item in locked["cases"]:
        y, rows = take_source(item,"target")
        idx = [i for i,r in enumerate(history["rows"]) if r["file"]==item["file"]]
        assert [history["rows"][k] for k in idx] == rows
        own = set.union(*(fingerprints(t) for t in torch.cat((history["x"][idx],y))))
        assert not old & own, (item["file"], "physical frame overlap outside its own original")
        old.update(own)
        values.append(y)
        records.extend(rows)
        cases.append(dict(file=item["file"], grouped_unique_frames=len(own), external_overlap=0))
    assert history["rows"]==records
    path=CACHE/f"dipred-measured-training-{sha_file(LOCK)[:20]}-target.pt"
    save(dict(y=torch.cat(values),rows=records),path)
    report=ROOT/"source_disjointness.csv"
    pd.DataFrame(cases).to_csv(report,index=False)
    write(TARGET,dict(code=sha_file(__file__),issue=sha_file(ISSUE),cache=path.name,cache_sha256=sha_file(path),old_observations=identities,
          old_labels=[old_y_receipt,new_y_receipt],physical_frames=sum(r["grouped_unique_frames"] for r in cases),
          cross_original_overlap=0,new_confirmation_opened=0,products={report.name:sha_file(report)}))
    print(len(values),"source originals passed content checks",flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("register","issue","target"))
    {"register":register,"issue":issue,"target":target}[parser.parse_args().action]()
