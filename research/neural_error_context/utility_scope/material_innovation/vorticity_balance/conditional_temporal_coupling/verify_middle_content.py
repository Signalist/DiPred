"""Hash complete projected vector frames from the admitted middle-source windows."""

from pathlib import Path

import pandas as pd

from acquire_poitiers import sha_file,write
from fit_smoother import targets
from issue_middle_source import ANCHORS,ISSUE,LOCK,OLD_ISSUE,OLD_TARGET,TARGET,checked
from measured_replay import EXPANDED,cache,observations
from register_prospective_band import fingerprints
from run_innovations import read_json

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"middle_source"
CONTENT = OUT/"frame_content_receipt.json"


def frames(windows):
    assert windows.ndim==5 and windows.shape[1:3]==(2,20)
    return set.union(*(fingerprints(w) for w in windows))


def run():
    previous = checked(OLD_ISSUE)
    previous_targets = checked(OLD_TARGET)
    issued = checked(ISSUE)
    targets_new = checked(TARGET)
    anchored = checked(ANCHORS)
    assert issued["rows"]==targets_new["rows"]==anchored["rows"]
    release = read_json(ISSUE)
    assert release["registration"]==sha_file(LOCK) and release["target_values_read"]==0
    assert read_json(TARGET)["issue"]==sha_file(ISSUE) and read_json(TARGET)["anchors"]==sha_file(ANCHORS)
    observations_old,evidence = observations()
    original,pinned = targets("measured")
    expanded,identity = cache(EXPANDED,"target.json")
    used = set()
    for f in (previous["x"],previous_targets["y"],*(p["x"] for p in observations_old.values()),original,expanded["y"]):
        used.update(frames(f))
    ledger = []
    seen = set()
    raw = pd.DataFrame(issued["rows"])
    old = pd.DataFrame(previous["rows"])
    assert set(raw.file)==set(old.file) and set(raw.boundary).isdisjoint(set(old.boundary))
    for name,q in raw.groupby("file"):
        ids = q.index.tolist()
        current = frames(issued["x"][ids]) | frames(targets_new["y"][ids])
        assert len(current)==120 and not used&current and not seen&current,(name,len(current),len(used&current),len(seen&current))
        seen.update(current)
        ledger.append(dict(file=name,unique_vector_frames=len(current),prior_frame_overlap=0,cross_original_overlap=0))
    assert len(seen)==3600
    output = OUT/"complete_vector_frames.csv"
    pd.DataFrame(ledger).to_csv(output,index=False)
    write(CONTENT,dict(code=sha_file(__file__),registration=sha_file(LOCK),
          issue=sha_file(ISSUE),anchors=sha_file(ANCHORS),targets=sha_file(TARGET),
          predecessor_window_check=sha_file(OUT/"source_exclusions.csv"),old_issued=sha_file(OLD_ISSUE),
          old_targets=[sha_file(OLD_TARGET),pinned,identity],old_archive=evidence,
          unique_vector_frames=len(seen),new_native_denoises=0,new_confirmation_opened=0,
          products={output.name:sha_file(output)}))
    print(len(seen),"complete projected velocity frames disjoint from previous releases",flush=True)


if __name__=="__main__":
    run()
