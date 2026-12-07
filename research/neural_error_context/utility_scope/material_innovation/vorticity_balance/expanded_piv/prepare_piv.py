"""Lock and recover real windows from additional, previously used PIV groups."""
import ast
from collections import defaultdict
from pathlib import Path

import pandas as pd
import torch

from acquire import CACHE, fingerprint, save, take_source
from acquire_poitiers import sha_file, write
from issue_centres import observed
from observed_balance import grid
from register_prospective_band import CAMP, COHORTS, canon, fingerprints, metarows
from run_innovations import read_json

ROOT = Path(__file__).resolve().parent
PRIOR = ROOT.parent / "independent_cylinder/modality_registration.json"
OUTPUT = ROOT / "registration.json"
DOMAIN = "real_controlled_cylinder"
CATALOG = COHORTS / "catalog.csv"


def ignore_reserved():
    former = CAMP.parent / "transferable_residuals"
    paths = (CAMP / "reservation.json", COHORTS / "reservation.json", COHORTS / "realpde_remaining_reservation.json",
             former / "confirm_cache.json", former / "reserve_cache.json")
    allowed_names = set()
    for path in paths:
        if not path.is_file():
            continue
        blob = read_json(path)
        if "panels" in blob:
            records = [r for role in ("confirmation", "confirm", "reserve") for r in blob["panels"].get(role, ())]
        else:
            records = blob.get("records", ())
        for r in records:
            if r.get("domain") in (DOMAIN, "controlled_cylinder") or (
                    r.get("geometry") == "controlled_cylinder" and r.get("modality") == "real"):
                if r.get("file"):
                    allowed_names.add(canon(r["file"]))
    return allowed_names, {f"{p.parent.name}/{p.name}": sha_file(p) for p in paths if p.is_file()}


def register():
    old = read_json(PRIOR)
    past = {canon(r["file"]) for r in old["original_records"]}
    groups = {int(r["group"]) for r in old["original_records"]}
    reserved, trace = ignore_reserved()
    inventory = pd.read_csv(CATALOG).query("domain==@DOMAIN").copy()
    inventory["used"] = inventory.previous_scored_or_training_roles.map(ast.literal_eval)
    eligible = inventory[~inventory.group.isin(groups) & inventory.official.eq("['remain']") &
                         ~inventory.file.map(canon).isin(reserved | past) &
                         inventory.used.map(bool)].copy()
    eligible["frequency"] = eligible.file.str.removesuffix(".h5").str.split("_").str[-1].astype(float)
    raw = metarows("controlled_cylinder", "real")
    note, declarations = [], []
    for group, candidates in eligible.groupby("group"):
        selected = []
        for v in candidates.sort_values("frequency").itertuples():
            r = raw[canon(v.file)]
            if not r["regular"] or abs(r["dt"] - .02) > 2e-5 or r["available_frames"] < 160:
                continue
            if r["dims"][1:] not in ([64, 128], [128, 256]):
                continue
            n = r["available_frames"]
            r.update(panel="expanded_development", ends=[38, 2 * ((n - 41) // 2)], coordinate_audit=grid(r),
                     previous_use=v.used, frequency=v.frequency)
            selected.append(r)
        assert len(selected) >= 2
        note.append(dict(group=int(group), eligible=len(selected)))
        declarations.extend((selected[0], selected[-1]))
    assert len(declarations) == 8
    r = dict(code=sha_file(__file__), protocol=sha_file(ROOT / "PROTOCOL.md"), catalog=sha_file(CATALOG),
             previous_archive=sha_file(PRIOR), reserved_registry=trace,
             available_total=len(inventory), source_table=note, previous_originals=len(past),
             previous_groups=sorted(groups), new_group_count=len(note), source=declarations, new_independent_opened=0,
             target_values_read=0)
    if OUTPUT.exists():
        assert read_json(OUTPUT) == r
    else:
        write(OUTPUT, r)
    return r


def collect():
    ref = register()
    inputs, observation_receipt = observed("measured")
    history = defaultdict(set)
    for x, r in zip(inputs["x"], inputs["rows"]):
        for f in fingerprints(x):
            history[f].add(r["file"])
    log, fields, rows = [], [], []
    for entry in ref["source"]:
        x, windows = take_source(entry, "observed")
        assert torch.equal(x[::2, :, 1::2], x[1::2, :, -10:])
        matches = set()
        tags = set.union(*(fingerprints(v) for v in x))
        for f in tags:
            matches.update(history.get(f, ()))
            history[f].add(entry["file"])
        assert not matches, (entry["file"], sorted(matches))
        rows.extend(windows)
        fields.append(x)
        log.append(dict(file=entry["file"], group=int(entry["group"]), frequency=entry["frequency"], windows=len(windows),
                        observed_frames=len(tags), overlaps=len(matches), field_sha256=fingerprint(x)))
    name = "expanded-piv-" + sha_file(OUTPUT)[:20] + "-observed.pt"
    p = CACHE / name
    save(dict(x=torch.cat(fields), rows=rows), p)
    table = ROOT / "observed.csv"
    pd.DataFrame(log).to_csv(table, index=False)
    write(ROOT / "observed.json", dict(registration=sha_file(OUTPUT), previous_observed=sha_file(observation_receipt),
          path=name, tensor=sha_file(p), samples=sha_file(table), files=len(log), windows=len(rows),
          new_native_denoises=0, target_values_read=0, independent_confirmation_opened=0))
    print(pd.DataFrame(log).drop(columns="field_sha256").to_string(index=False), flush=True)


if __name__ == "__main__":
    collect()
