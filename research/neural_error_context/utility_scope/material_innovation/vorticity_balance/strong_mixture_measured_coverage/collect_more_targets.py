"""Assemble supervised targets only after the broader observation-only issuance is locked."""

from collections import defaultdict
from pathlib import Path

import pandas as pd
import torch

from acquire import CACHE, save, take_source
from acquire_poitiers import sha_file
from capture_density import data
from data_band import MatchedWindows
from fit_horizon_state import save_receipt,verify
from issue_more_observed import OUT as ISSUED
from map_more_source_times import OUT as INVENTORY
from prepare_density import TARGET, verified
from register_prospective_band import fingerprints
from ridge_data import FOLDS
from run_innovations import read_json
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"broader_targets"


def measure():
    issued = verify(ISSUED)
    assert issued["future_targets_read"] == issued["new_confirmation_opened"] == 0
    assert issued["design"]["single_trajectory"]
    path = CACHE/issued["cache"]
    assert sha_file(path) == issued["tensor"]
    source = torch.load(path,map_location="cpu",weights_only=False)
    assert set(source) == {"x","native","clean","hidden","rows"}
    receipt_path = ISSUED/"receipt.json"
    if (OUT/"receipt.json").is_file():
        proof = verify(OUT)
        assert proof["issued"] == sha_file(receipt_path)
        assert proof["tensor"] == sha_file(CACHE/proof["cache"])
        return
    choice = defaultdict(set)
    for row in source["rows"]:
        choice[row["file"]].add(int(row["boundary"]))
        assert all(row["group"] not in FOLDS[k] for k in row["training_folds"])
    bank = MatchedWindows()
    panels, _, middle, _, _ = bank.measured
    known = set()
    for record in (*panels.values(),middle):
        for batch in (record["x"],record["y"]):
            for q in batch:
                known.update(fingerprints(q))
    previous, _, _ = data()
    for q,r in zip(previous["x"],verified(TARGET,"targets")["y"]):
        known.update(fingerprints(q) | fingerprints(r))
    cases = read_json(INVENTORY/"candidate_windows.json")["records"]
    all_y, all_rows, roster = [],[],[]
    for case in cases:
        ends = sorted(choice.get(case["file"],set()))
        if not ends:
            continue
        item = dict(case,ends=ends)
        y, rows = take_source(item,"target")
        assert len(y)==len(rows)==2*len(ends)
        assert torch.equal(y[::2,:,1::2],y[1::2,:,:10])
        all_y.append(y)
        all_rows.extend(dict(r,training_folds=case["training_folds"]) for r in rows)
        print(f"{case['file']}: {len(rows)} post-issuance development targets",flush=True)
    y = torch.cat(all_y)
    assert all_rows == source["rows"]
    own = defaultdict(set)
    for position in range(0,len(y),2):
        tags = set()
        for n in (position,position+1):
            tags.update(fingerprints(y[n]) | fingerprints(source["x"][n]))
        record = all_rows[position]
        key = (record["file"],int(record["boundary"]))
        collision = known.intersection(tags)
        shared = [t for t in tags if any(q != key for q in own[t])]
        assert not collision and not shared, (key,len(collision),len(shared))
        for n in tags:
            own[n].add(key)
        roster.append(dict(file=key[0],boundary=key[1],unique_vector_frames=len(tags),overlap=0))
    cache = CACHE/f"coverage-development-{sha_file(receipt_path)[:20]}-targets.pt"
    save(dict(y=y,rows=all_rows),cache)
    OUT.mkdir(exist_ok=True)
    pd.DataFrame(roster).to_csv(OUT/"content_check.csv",index=False)
    save_receipt(OUT,"receipt.json",code=sha_file(Path(__file__)),issued=sha_file(receipt_path),
                 existing_training_archive=sha_file(TARGET),cache=cache.name,tensor=sha_file(cache),
                 development_targets=len(y),prior_frame_content_matches=0,new_confirmation_opened=0,
                 deployable_cache_contains_targets=False,new_native_denoises=0)


if __name__ == "__main__":
    configure()
    measure()
