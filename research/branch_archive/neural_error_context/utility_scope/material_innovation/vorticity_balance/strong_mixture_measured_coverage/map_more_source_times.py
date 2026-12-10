"""Inventory nonoverlapping time coverage for previously used measured training originals."""

from pathlib import Path

import pandas as pd

from acquire_poitiers import sha_file, write
from fit_horizon_state import save_receipt
from prepare_density import registration_exclusions
from register_prospective_band import canon
from ridge_data import FOLDS
from run_innovations import read_json

ROOT = Path(__file__).resolve().parent
BALANCE = ROOT.parent/"measured_source_transfer/registration.json"
RECORDED = (
    (BALANCE, "cases"),
    (ROOT.parent/"independent_cylinder/modality_registration.json", "original_records"),
    (ROOT.parent/"conditional_temporal_coupling/middle_source/registration.json", "cases"),
    (ROOT.parent/"source_window_density/registration.json", "source"),
)
OUT = ROOT/"candidate_coverage"
MINIMUM_GAP = 80
WINDOWS_PER_ORIGINAL = 4


def new_boundaries(n, occupied):
    chosen = []
    candidates = list(range(38,n-40,2))
    for _ in range(WINDOWS_PER_ORIGINAL):
        gaps = {k:min(min(abs(k-z) for z in (*occupied,*chosen)), k+1, n-k) for k in candidates}
        if not gaps:
            break
        at, length = max(gaps.items(),key=lambda t:(t[1],-abs(t[0]-n/2),-t[0]))
        if length < MINIMUM_GAP:
            break
        chosen.append(at)
    return sorted(chosen)


def run():
    seen = {}
    for path, name in RECORDED:
        for rec in read_json(path)[name]:
            file = canon(rec["file"])
            seen.setdefault(file,set()).update(rec["ends"])
    reserved, active, _, reserve_receipts = registration_exclusions()
    roles, proposals, records = [], [], []
    for p in read_json(BALANCE)["cases"]:
        file = canon(p["file"])
        group = int(p["group"])
        eligible = file not in active and p["regular"] and abs(p["dt"]-.02)<2e-5
        old = sorted(seen[file])
        added = new_boundaries(p["available_frames"],old) if eligible else []
        assert not set(added)&set(old)
        assert all(abs(a-b)>=MINIMUM_GAP for a in added for b in old)
        folds = [k for k,x in enumerate(FOLDS) if group not in x]
        if added:
            assert folds
            proposals.append(dict(p,ends=added,panel="candidate_source_density",prior_boundaries=old,
                                  training_folds=folds))
        roles.append(dict(file=file,group=group,previous_windows=len(old),new_boundaries=len(added),
                          prospective_windows=2*len(added),active_confirmation=file in active,
                          historical_reservation=file in reserved,latest_source=True))
        records.extend(dict(fold=k,file=file,group=group,boundaries=len(added),windows=2*len(added))
                       for k in folds if added)
    OUT.mkdir(exist_ok=True)
    pd.DataFrame(roles).to_csv(OUT/"by_file.csv",index=False)
    pd.DataFrame(records).to_csv(OUT/"by_fold.csv",index=False)
    write(OUT/"candidate_windows.json",dict(records=proposals,query_role="already_used_source_originals",
          candidate_looks_at_forecasts=False, new_velocity_values_read=0,new_confirmation_opened=0))
    save_receipt(OUT,"receipt.json",code=sha_file(Path(__file__)),
                 source_hashes={str(p.relative_to(ROOT.parent)):sha_file(p) for p,_ in RECORDED},
                 reserve_receipts=reserve_receipts, minimum_raw_gap=MINIMUM_GAP, windows=2*sum(len(p["ends"])
                 for p in proposals), files=len(proposals),new_velocity_values_read=0,new_confirmation_opened=0)
    print(pd.DataFrame(records).groupby("fold").agg(files=("file","nunique"),windows=("windows","sum")).to_string(),
          flush=True)


if __name__ == "__main__":
    run()
