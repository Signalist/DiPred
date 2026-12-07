"""Issue seasonal development windows from the pinned numerical cylinder cohort."""
import argparse
import inspect
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch

from acquire import CACHE, fingerprint, save, take_source
from acquire_poitiers import sha_file, write
from issue_prospective_band import CHECKPOINT, ISSUE as PREVIOUS, TIMES, Forecaster, paths, validate_issue
from prepare_density import assert_no_repeated_frames, projected
from register_prospective_band import CAMP, COHORTS, DOMAIN, LOCK, canon, register
from ridge_data import FOLDS
from run_innovations import read_json
from train_prefix import configure


ROOT = Path(__file__).resolve().parent
DEFINITION = ROOT/"registration.json"
ISSUED = ROOT/"issue.json"
TARGET = ROOT/"target.json"
ENDPOINTS = (200,400,600,800)
OLDER_TARGET = LOCK.parent/"target.json"


def source_rows():
    frozen = register()
    assert frozen["source_files"]==16
    reservations = {}
    source_names = {canon(r["file"]) for r in frozen["source_data"]}
    for p in (CAMP/"reservation.json", COHORTS/"reservation.json", COHORTS/"realpde_remaining_reservation.json"):
        reg = read_json(p)
        rows = reg.get("records",[])
        rows = list(rows)+[v for group in reg.get("panels",{}).values() if isinstance(group,list) for v in group]
        names = {canon(v["file"]) for v in rows if isinstance(v,dict) and v.get("domain")==DOMAIN and "file" in v}
        assert not names.intersection(source_names)
        reservations[p.parent.name+"/"+p.name] = sha_file(p)
    cases = []
    for row in frozen["source_data"]:
        ends = sorted(row["ends"]+list(ENDPOINTS))
        assert all(b-a>=79 for a,b in zip(ends,ends[1:]))
        assert ends[0]>=38 and ends[-1]+40<row["available_frames"] and row["modality"]=="numerical"
        cases.append(dict(row,ends=list(ENDPOINTS),panel="interior_training"))
    lock = dict(files=cases,reservations=reservations,prior=sha_file(LOCK),prior_issue=sha_file(PREVIOUS),
        native_weights=sha_file(CHECKPOINT),native_steps=TIMES,reader=sha_file(inspect.getfile(take_source)),
        forecast=sha_file(inspect.getfile(Forecaster)),source=sha_file(__file__),protocol=sha_file(ROOT/"PROTOCOL.md"),
        folds=[list(g) for g in FOLDS],seed=42,new_confirmation_opened=0)
    if DEFINITION.exists():
        assert read_json(DEFINITION)==lock
    else:
        write(DEFINITION,lock)
    return cases


def cache_path(stage):
    return CACHE/f"dipred-numeric-window-density-{sha_file(DEFINITION)[:20]}-{stage}.pt"


def checked_receipt(note, stage):
    data = read_json(note)
    file = cache_path(stage)
    assert data["registration"]==sha_file(DEFINITION) and sha_file(file)==data["tensor"] and file.name==data["file"]
    return file,data


def issue():
    cases = source_rows()
    if ISSUED.is_file():
        checked_receipt(ISSUED,"issued")
        return
    assert not TARGET.exists()
    issued = Forecaster()
    issued.seed = {42:issued.seed[42]}
    details, observations, refs = [],[],[]
    for info in cases:
        x, rows = take_source(info,"observed")
        assert len(x)==8 and torch.equal(x[::2,:,1::2],x[1::2,:,-10:])
        forecasts = {}
        for rate in (1,2):
            picks = [i for i,r in enumerate(rows) if r["rate"]==rate]
            start = perf_counter()
            shared, seed = issued(x[picks].cuda(),rate)
            torch.cuda.synchronize()
            elapsed = (perf_counter()-start)*1000
            assert issued.spatial.engine.steps==TIMES and issued.spatial.engine.reference.denoises==4*len(picks)
            fields = {"native":shared["native"], "full":seed["42"]["full"], "strict_full":seed["42"]["strict_full"]}
            for j,i in enumerate(picks):
                rows[i].update(x_sha256=fingerprint(x[i]),native_sha256=fingerprint(fields["native"][j]),
                               native_denoises=4,strict_denoises=0,batch_size=len(picks),batch_ms=elapsed)
                forecasts[i] = {k:v[j] for k,v in fields.items()}
        observations.append(x)
        details.extend(rows)
        refs.extend(forecasts[j] for j in range(len(rows)))
        print(info["file"],len(rows),"training forecasts issued",flush=True)
    assert len(details)==128 and all(r["native_denoises"]==4 for r in details)
    data = dict(x=torch.cat(observations), rows=details, refs={k:torch.stack([r[k] for r in refs]) for k in refs[0]})
    out = cache_path("issued")
    save(data,out)
    ledger = ROOT/"issued.csv"
    pd.DataFrame(details).to_csv(ledger,index=False)
    write(ISSUED,dict(registration=sha_file(DEFINITION),file=out.name,tensor=sha_file(out),windows=len(details),
        native_denoises=sum(r["native_denoises"] for r in details),ledger=sha_file(ledger),
        strict_denoises=0,target_values_read=0,new_confirmation_opened=0))


def previous(include_targets=False):
    q, t = paths()
    validated = validate_issue(q)
    packet = torch.load(q,map_location="cpu",weights_only=False)
    target_note = None
    if include_targets:
        sealed = read_json(OLDER_TARGET)
        assert sealed["tensor"]==sha_file(t) and sealed["issue"]==sha_file(PREVIOUS)
        packet["y"] = torch.load(t,map_location="cpu",weights_only=False)["y"]
        target_note = sha_file(OLDER_TARGET)
    assert len(packet["rows"])==validated["windows"]==64
    return packet,dict(issued=sha_file(PREVIOUS),target=target_note)


def target():
    cases = source_rows()
    f,r = checked_receipt(ISSUED,"issued")
    if TARGET.is_file():
        checked_receipt(TARGET,"target")
        return
    new = torch.load(f,map_location="cpu",weights_only=False)
    y,rows = projected(cases,"target")
    assert len(y)==len(rows)==r["windows"]==128
    assert all(meta=={k:seen[k] for k in meta} for meta,seen in zip(rows,new["rows"]))
    old, note = previous(include_targets=True)
    check = assert_no_repeated_frames(new,y,{"numerical":dict(x=old["x"],y=old["y"],rows=pd.DataFrame(old["rows"]))})
    dest = cache_path("target")
    save(dict(y=y,rows=rows),dest)
    write(TARGET,dict(registration=sha_file(DEFINITION),issue=sha_file(ISSUED),file=dest.name,tensor=sha_file(dest),
                      previous=note,overlap=check,new_confirmation_opened=0))
    print(check,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("issue","target"))
    options = parser.parse_args()
    configure()
    torch.set_num_threads(4)
    (issue if options.stage=="issue" else target)()
