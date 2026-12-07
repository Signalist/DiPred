"""Issue non-overlapping middle windows from previously admitted measured training originals."""

import argparse
import inspect
from pathlib import Path

import pandas as pd
import torch

from acquire import CACHE,fingerprint,save,take_source
from acquire_poitiers import sha_file,write
from fit_smoother import targets
from issue_history_response import PureHistory
from issue_measured_source import ISSUE as OLD_ISSUE,LOCK as OLD_LOCK,TARGET as OLD_TARGET,SEEDS
from issue_prospective_band import Forecaster,TIMES
from issue_source_anchors import reference_batch
from measured_replay import EXPANDED,cache,observations
from register_prospective_band import fingerprints
from regime_data import HISTORY
from ridge_data import FOLDS
from run_innovations import read_json
from state_data import CHECKPOINT
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"middle_source"
LOCK = OUT/"registration.json"
ISSUE = OUT/"issue.json"
ANCHORS = OUT/"anchors.json"
TARGET = OUT/"targets.json"
BOUNDARIES = (280,700)


def checked(path):
    receipt = read_json(path)
    item = CACHE/receipt["cache"]
    assert sha_file(item)==receipt["cache_sha256"]
    return torch.load(item,map_location="cpu",weights_only=False)


def create():
    old = read_json(OLD_LOCK)
    admitted = [dict(case,ends=list(BOUNDARIES)) for case in old["cases"]]
    assert len(admitted)==30 and len({x["file"] for x in admitted})==30
    for a,b in zip(old["cases"],admitted):
        locations = sorted(a["ends"] + b["ends"])
        assert min(locations)>=38 and max(locations)+40<b["available_frames"]
        assert all(y-x>78 for x,y in zip(locations,locations[1:]))
    OUT.mkdir(exist_ok=True)
    stamp = dict(code=sha_file(__file__),protocol=sha_file(ROOT/"COVERAGE_PROTOCOL.md"),
                 prior=sha_file(OLD_LOCK),issued=sha_file(OLD_ISSUE),prior_targets=sha_file(OLD_TARGET),
                 forecast_code=sha_file(inspect.getfile(Forecaster)),reader=sha_file(inspect.getfile(take_source)),
                 native_checkpoint=sha_file(CHECKPOINT),steps=TIMES,cases=admitted,
                 target_values_read=0,new_confirmation_opened=0)
    if not LOCK.exists():
        write(LOCK,stamp)
    assert read_json(LOCK)==stamp
    return admitted


def issue():
    cases = create()
    if ISSUE.exists():
        assert read_json(ISSUE)["registration"]==sha_file(LOCK)
        checked(ISSUE)
        return
    configure()
    torch.set_num_threads(4)
    old = checked(OLD_ISSUE)
    previous,_ = observations()
    known = fingerprints(old["x"])
    for q in previous.values():
        known.update(fingerprints(q["x"]))
    observed,table = [],[]
    for r in cases:
        past,meta = take_source(r,"observed")
        codes = fingerprints(past)
        assert not codes & known, r["file"]
        known.update(codes)
        observed.append(past)
        table.extend(meta)
    x = torch.cat(observed)
    assert len(x)==120
    engine = Forecaster()
    ledger = pd.DataFrame(table)
    keep = {}
    for rate,slots in ledger.groupby("rate"):
        for start in range(0,len(slots),4):
            idx = slots.index.tolist()[start:start+4]
            shared,by_seed = engine(x[idx].cuda(),int(rate))
            model = engine.spatial.engine
            assert model.steps==TIMES and model.reference.denoises==4*len(idx)
            fields = {q:shared[q] for q in ("native","ordinary_ridge","strong_state_history",
                                           "strong_direct","simple_refit","empirical","fforma6")}
            fields["full_ensemble"] = torch.stack([by_seed[str(s)]["full"] for s in SEEDS]).mean(0)
            fields[HISTORY] = torch.stack([by_seed[str(s)]["strict_full"] for s in SEEDS]).mean(0)
            for k,v in fields.items():
                keep.setdefault(k,torch.empty_like(x))[idx] = v.cpu()
            print(rate,start+len(idx),"middle source issued",flush=True)
    cachefile = CACHE/f"dipred-measured-middle-{sha_file(LOCK)[:20]}-issued.pt"
    save(dict(x=x,refs=keep,rows=table),cachefile)
    receipt = OUT/"observation_paths.csv"
    ledger.assign(observed_sha=[fingerprint(p) for p in x],native_denoises=4).to_csv(receipt,index=False)
    write(ISSUE,dict(registration=sha_file(LOCK),cache=cachefile.name,cache_sha256=sha_file(cachefile),
          new_native_denoises=4*len(x),target_values_read=0,new_confirmation_opened=0,
          products={receipt.name:sha_file(receipt)}))


@torch.no_grad()
def anchors():
    issued = read_json(ISSUE)
    assert issued["registration"]==sha_file(LOCK) and issued["target_values_read"]==0
    if ANCHORS.exists():
        assert read_json(ANCHORS)["issue"]==sha_file(ISSUE)
        checked(ANCHORS)
        return
    configure()
    torch.set_num_threads(4)
    fields = checked(ISSUE)
    assert "y" not in fields
    grid = fields["x"]
    rows = pd.DataFrame(fields["rows"])
    refs = fields["refs"]
    engines = [PureHistory(fold) for fold in range(len(FOLDS))]
    results = [torch.empty_like(grid).unsqueeze(1).repeat(1,2,1,1,1,1) for _ in FOLDS]
    for rate,bins in rows.groupby("rate"):
        for j in range(0,len(bins),2):
            ids = bins.index.tolist()[j:j+2]
            native,h,upstream = (refs[k][ids].cuda() for k in ("native",HISTORY,"strong_state_history"))
            sent = reference_batch(grid[ids].cuda(),int(rate),native,h,upstream,engines)
            for slot,value in enumerate(sent):
                results[slot][ids] = value
            print(rate,j+len(ids),"middle source anchors issued",flush=True)
    assert all(net.path.native is None and net.path.center.issue.native is None for net in engines)
    path = CACHE/f"dipred-measured-middle-{sha_file(LOCK)[:20]}-anchors.pt"
    save(dict(anchors=results,rows=fields["rows"]),path)
    write(ANCHORS,dict(issue=sha_file(ISSUE),cache=path.name,cache_sha256=sha_file(path),
          code=sha_file(inspect.getfile(reference_batch)),new_native_denoises=0,target_values_read=0,
          new_confirmation_opened=0))


def target():
    cases = read_json(LOCK)["cases"]
    issued = checked(ISSUE)
    anchored = checked(ANCHORS)
    assert issued["rows"]==anchored["rows"] and "y" not in issued and "y" not in anchored
    if TARGET.exists():
        assert read_json(TARGET)["issue"]==sha_file(ISSUE) and read_json(TARGET)["anchors"]==sha_file(ANCHORS)
        checked(TARGET)
        return
    old = checked(OLD_ISSUE)
    old_y = checked(OLD_TARGET)
    previous,archive = observations()
    original,proof = targets("measured")
    expanded,identity = cache(EXPANDED,"target.json")
    known = set()
    for a in (old["x"],old_y["y"],*(q["x"] for q in previous.values()),original,expanded["y"]):
        known.update(fingerprints(a))
    y,rows,check = [],[],[]
    for case in cases:
        future,entries = take_source(case,"target")
        ids = [j for j,r in enumerate(issued["rows"]) if r["file"]==case["file"]]
        assert [issued["rows"][i] for i in ids]==entries
        fingerprint = fingerprints(issued["x"][ids])|fingerprints(future)
        assert not known & fingerprint,case["file"]
        known.update(fingerprint)
        y.append(future)
        rows.extend(entries)
        check.append(dict(file=case["file"],unique_frames=len(fingerprint),other_overlap=0))
    assert rows==issued["rows"]
    path = CACHE/f"dipred-measured-middle-{sha_file(LOCK)[:20]}-target.pt"
    save(dict(y=torch.cat(y),rows=rows),path)
    exclusions = OUT/"source_exclusions.csv"
    pd.DataFrame(check).to_csv(exclusions,index=False)
    write(TARGET,dict(issue=sha_file(ISSUE),anchors=sha_file(ANCHORS),cache=path.name,cache_sha256=sha_file(path),
          prior_archive=archive,prior_target_ids=[proof,identity,sha_file(OLD_TARGET)],
          new_native_denoises=0,new_confirmation_opened=0,products={exclusions.name:sha_file(exclusions)}))
    print("unique middle frames",sum(x["unique_frames"] for x in check),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("register","issue","anchors","target"))
    {"register":create,"issue":issue,"anchors":anchors,"target":target}[parser.parse_args().phase]()
