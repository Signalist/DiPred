"""Register and issue additional labeled training windows from previously used originals."""
import argparse
import inspect
from collections import defaultdict
from pathlib import Path

import pandas as pd
import torch

from acquire import CACHE, fingerprint, save, take_source
from acquire_poitiers import sha_file, write
from condition_issue import CHECKPOINT, STEPS, Native, directions, native_defaults, native_map
from fit_signed_state import FOLDS
from issue_centres import identity, means, observed
from issue_history_response import PureHistory
from kinematics_data import physical
from prepare_piv import ignore_reserved
from register_prospective_band import CAMP, COHORTS, canon, fingerprints
from run_innovations import read_json
from train_prefix import configure
from utility_data import banks


ROOT = Path(__file__).resolve().parent
REGISTRATION = ROOT / "registration.json"
ISSUED = ROOT / "issue.json"
TARGET = ROOT / "targets.json"
MEASURED = ROOT.parent / "independent_cylinder/modality_registration.json"
ENDPOINTS = (200, 400, 600, 800)
ISSUED_CODE = "91bb70a4d90c79a816e00fafca0e4c470350577332fb5d114c2f80c13cb00d99"


def registration_exclusions():
    excluded, receipts = ignore_reserved()
    historical = {}
    previous = CAMP.parent / "transferable_residuals"
    for role in ("confirm", "reserve"):
        registration = previous / f"{role}_cache.json"
        score = previous / f"{role}_leads.csv"
        assert score.is_file() and not pd.read_csv(score).empty
        historical[role] = {canon(r["file"]) for r in read_json(registration)["records"]
                            if r.get("domain")=="controlled_cylinder"}
        receipts[f"transferable_residuals/{role}_leads.csv"] = sha_file(score)
    active = (CAMP/"reservation.json", COHORTS/"reservation.json", COHORTS/"realpde_remaining_reservation.json")
    current = set()
    for path in active:
        obj = read_json(path)
        rows = [*obj.get("records", ()), *(r for group in obj.get("panels", {}).values() for r in group)]
        current.update(canon(r["file"]) for r in rows if r.get("file") and
                       (r.get("domain")=="real_controlled_cylinder" or
                        (r.get("geometry")=="controlled_cylinder" and r.get("modality")=="real")))
    return excluded, current, historical, receipts


def register():
    previous = read_json(MEASURED)
    reserved, current, historical, reserve_hashes = registration_exclusions()
    assert previous["files"] == 16
    originals = []
    already_scored_reservations = {}
    for r in previous["original_records"]:
        key = canon(r["file"])
        assert key not in current
        if key in reserved:
            known = [role for role in r["prior"] if role in historical and key in historical[role]]
            assert known
            already_scored_reservations[r["file"]] = known
        boundaries = sorted(r["ends"] + list(ENDPOINTS))
        assert all(b-a>=79 for a,b in zip(boundaries,boundaries[1:]))
        assert boundaries[0]>=38 and boundaries[-1]+40 < r["available_frames"]
        assert r["regular"] and abs(r["dt"]-.02)<2e-5
        originals.append(dict(r, ends=list(ENDPOINTS), panel="added_training_windows"))
    existing, proof = observed("measured")
    assert {r["file"] for r in originals} == {r["file"] for r in existing["rows"]}
    archive = (ROOT.parent / "matched_history_response/issue_receipt.json",
               ROOT.parent / "piv_signed_utility/recenter/issue.json")
    record = dict(source=originals, original_registration=sha_file(MEASURED), previous_issue=sha_file(proof),
                  reservation_metadata=reserve_hashes, historical_reservation_reuse=already_scored_reservations,
                  protocol=sha_file(ROOT/"PROTOCOL.md"),
                  code=sha_file(__file__), native_code=sha_file(Path(inspect.getfile(native_map))),
                  backbone=sha_file(CHECKPOINT), native_steps=list(STEPS), starting_noise="registered zero initial sample",
                  sampler="native", centre=identity(), centre_checks={p.parent.name:sha_file(p) for p in archive},
                  folds=[list(x) for x in FOLDS], future_values_read=0, new_confirmation_opened=0)
    if REGISTRATION.exists():
        locked = read_json(REGISTRATION)
        if ISSUED.exists() and locked["code"] == ISSUED_CODE:
            record["code"] = ISSUED_CODE
        assert locked==record
    else:
        write(REGISTRATION,record)
    return originals


def cache_path(stage):
    return CACHE / f"piv-source-density-{sha_file(REGISTRATION)[:20]}-{stage}.pt"


def verified(receipt_file, stage):
    proof = read_json(receipt_file)
    cache = cache_path(stage)
    assert proof["registration"] == sha_file(REGISTRATION)
    assert proof["cache"]==cache.name and sha_file(cache)==proof["tensor"]
    # This process writes the archive and binds its full digest before reading.
    # The installed weights-only loader cannot decode the float time metadata.
    return torch.load(cache, map_location="cpu", weights_only=False)


def projected(record, kind):
    values, panels = [], []
    for row in record:
        z, m = take_source(row, kind)
        values.append(z)
        panels.extend(m)
    return torch.cat(values), panels


@torch.no_grad()
def sample(x):
    model = Native()
    native_defaults()
    calls = []
    hook = model.net.net.register_forward_pre_hook(lambda _, args: calls.append(int(args[1][0])))
    values = []
    try:
        for i in range(0,len(x),4):
            calls.clear()
            clip = x[i:i+4].cuda().contiguous()
            normalized = (clip-model.mean)/model.std
            b = native_map(model,normalized,torch.zeros_like(normalized))
            assert calls==list(STEPS) and b.isfinite().all() and b.shape==clip.shape
            values.append(b.cpu())
    finally:
        hook.remove()
    return torch.cat(values)


@torch.no_grad()
def train_anchors(x, native, rows):
    collected = {}
    for fold, groups in enumerate(FOLDS):
        history = PureHistory(fold)
        selected = [i for i,r in enumerate(rows) if r["group"] not in groups]
        result = {}
        for rate in (1,2):
            batch = [i for i in selected if rows[i]["rate"]==rate]
            for start in range(0,len(batch),4):
                ids = batch[start:start+4]
                inputs = x[ids].cuda().contiguous()
                upstream = physical(history.path.center(inputs)[0])
                pure = torch.stack([m(inputs, rate) for m in history.path.strict])
                proxy = pure.mean(0)
                centre = history.point(inputs,upstream,proxy,rate)
                direction = directions(inputs,history.path.helper)["aligned"]
                response = history.secant(inputs,rate,direction)
                with_native, zero_native = means((inputs,native[ids].cuda(),[rows[i] for i in ids]),
                                                   centre,proxy,upstream,response,fold,history.path.helper)
                strict_id = type(history.path).__init__.__globals__["SEEDS"].index(42)
                field = torch.stack((centre+with_native,centre+zero_native,pure[strict_id]),dim=1).cpu()
                assert field.isfinite().all()
                result.update(zip(ids,field))
        assert set(selected)==set(result) and history.path.native is None and history.path.center.issue.native is None
        assert all(not m.source.spatial.engine.steps for m in history.path.strict)
        collected[str(fold)] = dict(indices=selected, fields=torch.stack([result[i] for i in selected]))
        print("Issued additional training anchors",fold,len(selected),flush=True)
    return collected


def issue():
    spec = register()
    if ISSUED.exists():
        verified(ISSUED,"issued")
        return
    assert not TARGET.exists()
    x, rows = projected(spec,"observed")
    assert len(x)==len(rows)==128 and torch.equal(x[::2,:,1::2],x[1::2,:,-10:])
    native = sample(x)
    print("Issued single Native trajectory",len(x),"windows",flush=True)
    anchors = train_anchors(x,native,rows)
    dest = cache_path("issued")
    save(dict(x=x, native=native, rows=rows, anchors=anchors),dest)
    timeline = ROOT/"issued.csv"
    pd.DataFrame([dict(r, x_sha256=fingerprint(p), native_sha256=fingerprint(b), native_denoises=len(STEPS))
                  for r,p,b in zip(rows,x,native)]).to_csv(timeline,index=False)
    write(ISSUED,dict(registration=sha_file(REGISTRATION), cache=dest.name, tensor=sha_file(dest),
                      ledger=sha_file(timeline), targets_read=0, folds={k:len(v["indices"]) for k,v in anchors.items()},
                      new_native_denoises=len(STEPS)*len(x), new_confirmation_opened=0, windows=len(x)))


def assert_no_repeated_frames(new, future, existing):
    archive = defaultdict(set)
    measured = {}
    for panel, p in existing.items():
        for i, x in enumerate(p["x"]):
            for f in fingerprints(x) | fingerprints(p["y"][i]):
                archive[f].add((panel,p["rows"].iloc[i].file))
    for i, row in enumerate(new["rows"]):
        tag = (row["file"],row["boundary"])
        for f in fingerprints(new["x"][i]) | fingerprints(future[i]):
            assert f not in archive and measured.get(f,tag)==tag, (tag,archive.get(f),measured.get(f))
            measured[f] = tag
    return dict(new_unique_vector_frames=len(measured), registered_eval_unique_vector_frames=len(archive),
                exact_overlap_against_evaluation=0, exact_overlap_between_new_boundaries=0)


def targets():
    spec = register()
    new = verified(ISSUED,"issued")
    if TARGET.exists():
        assert read_json(TARGET)["issue"]==sha_file(ISSUED)
        verified(TARGET,"targets")
        return
    y, rows = projected(spec,"target")
    assert rows==new["rows"] and len(y)==len(rows)==128
    existing, proof, _ = banks()
    trace = assert_no_repeated_frames(new,y,existing)
    dest = cache_path("targets")
    save(dict(y=y,rows=rows),dest)
    write(TARGET,dict(registration=sha_file(REGISTRATION), issue=sha_file(ISSUED), code=sha_file(__file__), cache=dest.name,
                      tensor=sha_file(dest), overlap=trace, evaluation=proof, new_confirmation_opened=0))
    print(trace,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("issue","targets"))
    args = parser.parse_args()
    configure()
    torch.set_num_threads(4)
    if args.stage=="issue":
        issue()
    else:
        targets()
