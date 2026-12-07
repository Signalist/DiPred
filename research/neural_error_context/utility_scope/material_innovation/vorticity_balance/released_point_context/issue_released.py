"""Cache the actual released Native-aware ensemble on new disjoint numerical training windows."""
import argparse
import inspect
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch

from acquire import CACHE, fingerprint, save, take_source
from acquire_poitiers import sha_file, write
from fit_numerical import train_windows
from issue_prospective_band import CHECKPOINT, TIMES, Forecaster
from issue_training_windows import DEFINITION as DENSITY, ISSUED as DENSITY_ISSUE, TARGET as DENSITY_TARGET
from issue_training_windows import previous, source_rows
from native_components_history import SEEDS
from prepare_density import assert_no_repeated_frames, projected
from register_prospective_band import LOCK as ORIGINAL_LOCK, register
from ridge_data import FOLDS
from run_innovations import read_json
from train_prefix import configure


ROOT = Path(__file__).resolve().parent
REGISTER = ROOT/"registration.json"
ISSUE = ROOT/"issue.json"
TARGET = ROOT/"target.json"
ENDPOINTS = (120,300,500,700)


def registration():
    density = source_rows()
    original = register()
    endings = {r["file"]:r["ends"] for r in original["source_data"]}
    cases = []
    for row in density:
        disjoint = sorted(endings[row["file"]] + row["ends"] + list(ENDPOINTS))
        assert all(a%2==0 for a in disjoint)
        assert all(b-a>=79 for a,b in zip(disjoint,disjoint[1:]))
        assert disjoint[0]>=38 and disjoint[-1]+40<row["available_frames"]
        cases.append(dict(row,ends=list(ENDPOINTS),panel="strong_point_training"))
    assert len(cases)==16
    pin = dict(code=sha_file(__file__),protocol=sha_file(ROOT/"DATA_PROTOCOL.md"),
               original=sha_file(ORIGINAL_LOCK), previous_registration=sha_file(DENSITY),
               native_weights=sha_file(CHECKPOINT), native_steps=TIMES,
               issuer=sha_file(inspect.getfile(Forecaster)), source_reader=sha_file(inspect.getfile(take_source)),
               folds=[list(g) for g in FOLDS], release_seeds=list(SEEDS),cases=cases,
               target_values_read=0,new_confirmation_opened=0)
    if REGISTER.exists():
        assert read_json(REGISTER)==pin
    else:
        write(REGISTER,pin)
    return cases


def cache(stage):
    return CACHE/f"dipred-released-point-{sha_file(REGISTER)[:20]}-{stage}.pt"


def verified(note, stage):
    proof = read_json(note)
    p = cache(stage)
    assert proof["file"]==p.name and proof["registration"]==sha_file(REGISTER) and sha_file(p)==proof["tensor"]
    return torch.load(p,map_location="cpu",weights_only=False), proof


def issue(cases):
    if ISSUE.exists():
        verified(ISSUE,"issue")
        return
    assert not TARGET.exists()
    engine = Forecaster()
    assert tuple(engine.seed)==SEEDS
    observed, samples, ledger = [],[],[]
    for info in cases:
        x, rows = take_source(info,"observed")
        assert len(x)==len(rows)==8 and torch.equal(x[::2,:,1::2],x[1::2,:,-10:])
        held = {}
        for rate in (1,2):
            ids = [i for i,r in enumerate(rows) if r["rate"]==rate]
            start = perf_counter()
            shared,pred = engine(x[ids].cuda().contiguous(),rate)
            torch.cuda.synchronize()
            elapsed = 1000*(perf_counter()-start)
            assert engine.spatial.engine.steps==TIMES and engine.spatial.engine.reference.denoises==4*len(ids)
            assert all(m.pure_history.spatial.engine.steps==[] for m in engine.seed.values())
            h = torch.stack([pred[str(s)]["strict_full"] for s in SEEDS])
            v = torch.stack([pred[str(s)]["full"] for s in SEEDS])
            refs = dict(native=shared["native"],full_ensemble=v.mean(0),history_ensemble=h.mean(0),history_query=h[0],
                        full_single=v[0],blend_ensemble=torch.stack([pred[str(s)]["fit_blend"] for s in SEEDS]).mean(0))
            for j,i in enumerate(ids):
                held[i] = {k:v[j] for k,v in refs.items()}
                rows[i].update(x_sha256=fingerprint(x[i]),backbone_calls=4,history_calls=0,
                               elapsed_ms=elapsed,**{k+"_sha256":fingerprint(value) for k,value in held[i].items()})
        observed.append(x)
        samples.extend(held[i] for i in range(len(rows)))
        ledger.extend(rows)
        print(info["file"],len(rows),"frozen full-band training windows",flush=True)
    assert len(ledger)==len(samples)==128
    stack = {k:torch.stack([v[k] for v in samples]) for k in samples[0]}
    out = cache("issue")
    save(dict(x=torch.cat(observed),refs=stack,rows=ledger),out)
    audit = ROOT/"issued.csv"
    pd.DataFrame(ledger).to_csv(audit,index=False)
    write(ISSUE,dict(registration=sha_file(REGISTER),file=out.name,tensor=sha_file(out),
        windows=len(ledger),new_native_denoises=sum(r["backbone_calls"] for r in ledger),
        target_values_read=0,new_confirmation_opened=0,products={audit.name:sha_file(audit)}))


def targets(cases):
    if TARGET.exists():
        verified(TARGET,"target")
        return
    packed,proof = verified(ISSUE,"issue")
    assert len(packed["x"])==proof["windows"]==128 and "y" not in packed
    truth, rows = projected(cases,"target")
    assert all(r=={k:a[k] for k in r} for r,a in zip(rows,packed["rows"])) and len(truth)==len(rows)==128
    original, _ = previous(include_targets=True)
    density = train_windows()
    existing = {k:dict(x=p["x"],y=p["y"],rows=pd.DataFrame(p["rows"]))
                for k,p in (("held_endpoints",original),("previous_training",density))}
    check = assert_no_repeated_frames(packed,truth,existing)
    check["previous_unique_vector_frames"] = check.pop("registered_eval_unique_vector_frames")
    check["exact_overlaps_against_previous_windows"] = check.pop("exact_overlap_against_evaluation")
    out = cache("target")
    save(dict(y=truth,rows=rows),out)
    write(TARGET,dict(registration=sha_file(REGISTER),file=out.name,tensor=sha_file(out),overlap=check,
                      issue=sha_file(ISSUE),prior_issue=sha_file(DENSITY_ISSUE),prior_target=sha_file(DENSITY_TARGET),
                      training_windows=len(rows),new_confirmation_opened=0))
    print(check,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("register","issue","target"))
    args = parser.parse_args()
    configure()
    cases = registration()
    if args.action=="issue":
        issue(cases)
    elif args.action=="target":
        targets(cases)
