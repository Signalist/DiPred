"""Freeze additional source member candidates before any new speed fields."""

from coverage_design import HERE, OUT as REGISTERED

from hashlib import sha256

import pandas as pd

from fit_phase import save, trusted
from kinematics_data import digest

OUT = HERE/"member_extension"


def run():
    clocks = pd.read_csv(REGISTERED/"source_clock.csv")
    root = HERE/"source_inventory"
    trusted(root,"source_member_slots.csv")
    source = pd.read_csv(root/"source_member_slots.csv")
    collected = []
    for file,g in source.groupby("file"):
        c = clocks[clocks.file.eq(file)]
        assert len(c)==12 and set(c.member)==set(g[g.registered].canonical_member_slot)
        origins = sorted(c.origin.unique())
        assert origins==[0,48,96,160]
        candidates = g[~g.registered].copy()
        candidates["rank_key"] = candidates.canonical_member_slot.map(
            lambda u:sha256(f"rbc-source-initial-condition-2026-v1:{file}:{u}".encode()).hexdigest())
        candidates = candidates.sort_values("rank_key").reset_index(drop=True)
        candidates.insert(0,"reservation_rank",candidates.index+1)
        candidates["selected"] = candidates.reservation_rank.le(3)
        collected.append(candidates.drop(columns="rank_key"))
    table = pd.concat(collected,ignore_index=True)
    assert table[table.selected].groupby("file").size().eq(3).all()
    OUT.mkdir(exist_ok=True)
    table.to_csv(OUT/"reservations.csv",index=False)
    intervals = pd.DataFrame([(row.file,row.canonical_member_slot,start)
                              for row in table[table.selected].itertuples() for start in origins],
                             columns=("file","member","origin"))
    intervals.to_csv(OUT/"train_manifest.csv",index=False)
    save(OUT,definition=digest(HERE/"MEMBER_EXTENSION.md"),code=digest(HERE/"register_member_extension.py"),
         source_metadata=digest(root/"receipt.json"),existing_registration=digest(REGISTERED/"receipt.json"),
         original_files=10,new_member_slots=30,prospective_windows=len(intervals),velocity_read=False,
         requires_content_dedup_before_use=True,new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    run()
