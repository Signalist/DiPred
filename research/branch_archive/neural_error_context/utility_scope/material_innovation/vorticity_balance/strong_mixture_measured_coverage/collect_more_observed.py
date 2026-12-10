"""Bind additional development observations and audit content-level duplication."""

from collections import defaultdict
from pathlib import Path

import pandas as pd
import torch

from acquire import CACHE, fingerprint, save, take_source
from acquire_poitiers import sha_file
from capture_density import data
from data_band import MatchedWindows
from fit_horizon_state import save_receipt, verify
from map_more_source_times import OUT as INVENTORY
from register_prospective_band import fingerprints
from run_innovations import read_json
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"broader_observed"


def collect():
    candidate = INVENTORY/"candidate_windows.json"
    verify(INVENTORY)
    bank = MatchedWindows()
    existing = bank.measured[3]
    density, rows, _ = data()
    known = defaultdict(set)
    for (file,end,rate),v in existing.items():
        for tag in fingerprints(v):
            known[tag].add((file,int(end)))
    for row,x in zip(rows.itertuples(),density["x"]):
        for tag in fingerprints(x):
            known[tag].add((row.file,int(row.boundary)))
    records, clips, accepted, rejects = [], [], [], []
    OUT.mkdir(exist_ok=True)
    for case in read_json(candidate)["records"]:
        observations, roster = take_source(case,"observed")
        assert len(observations) == 2*len(case["ends"])
        assert torch.equal(observations[::2,:,1::2],observations[1::2,:,-10:])
        for n in range(0,len(roster),2):
            a,b = roster[n:n+2]
            assert a["file"] == b["file"] == case["file"] and a["boundary"] == b["boundary"]
            assert [a["rate"],b["rate"]] == [1,2]
            tag = (a["file"],int(a["boundary"]))
            sample = observations[n:n+2]
            unique = fingerprints(sample[0]) | fingerprints(sample[1])
            overlap = set().union(*(known.get(k,set()) for k in unique))
            if overlap:
                rejects.append(dict(file=a["file"],boundary=a["boundary"],
                                    existing=[f"{item[0]}@{item[1]}" for item in sorted(overlap)]))
                continue
            for k in unique:
                known[k].add(tag)
            keep = [dict(row, training_folds=case["training_folds"]) for row in (a,b)]
            accepted.extend(keep)
            records.extend(dict(row, vector_frame_hashes=len(unique),x_sha256=fingerprint(x)) for row,x in zip(keep,sample))
            clips.append(sample)
        print(f"{case['file']}: {len(accepted)} accepted development windows to date",flush=True)
    where = CACHE/f"coverage-development-{sha_file(candidate)[:20]}-observed.pt"
    cache = torch.cat(clips)
    assert len(cache)==len(accepted) and cache.isfinite().all()
    assert not rejects or len(accepted)<verify(INVENTORY)["windows"]
    save(dict(x=cache,rows=accepted),where)
    pd.DataFrame(records).to_csv(OUT/"windows.csv",index=False)
    pd.DataFrame(rejects,columns=("file","boundary","existing")).to_csv(OUT/"content_rejected.csv",index=False)
    save_receipt(OUT,"receipt.json",code=sha_file(Path(__file__)),candidate=sha_file(candidate),
                 source=bank.provenance,cache=where.name,tensor=sha_file(where),observed_windows=len(accepted),
                 original_files=len({r["file"] for r in accepted}),content_rejected_pairs=len(rejects),
                 future_targets_read=0,new_native_denoises=0,new_confirmation_opened=0)


if __name__ == "__main__":
    configure()
    collect()
