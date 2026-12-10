"""Issue all locked methods from one original DiPred trajectory for each measured PIV window."""

import argparse
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch

from acquire import fingerprint, save
from acquire_poitiers import CACHE, HERE, sha_file, write
from cylinder_data import BASE
from fit_cylinder_state import predict, restore
from issue_prospective_band import Forecaster, paths as old_paths, validate_issue as validate_old_issue
from issue_cylinder_state import TIMES
from kinematics_data import digest
from lock_models import LOCK, PARALLEL, TIMING
from motion_controls import transformed
from poitiers_panel import CASES, CASES_DIR, REGISTRATION, VELOCITY_RATIO, case_registration, registration, velocity
from projected_phase import short_issues
from reflect_timing import reflect
from register_prospective_band import collisions, fingerprints, references, update_history
from run_innovations import read_json
from train_prefix import configure

ISSUE = HERE / "issue.json"


def paths():
    name = digest(REGISTRATION)[:20]
    return tuple(CACHE / f"{name}-{k}.pt" for k in ("issued", "labels"))


def known_frame_bank():
    bank = references()
    old, target = old_paths()
    validate_old_issue(old)
    target_identity = read_json(Path(__file__).resolve().parent.parent / "prospective_full_band" / "target.json")
    assert sha_file(target) == target_identity["tensor"]
    source = torch.load(old, map_location="cpu", weights_only=False)
    future = torch.load(target, map_location="cpu", weights_only=True)
    update_history(bank, source["x"], source["rows"])
    update_history(bank, future["y"], source["rows"])
    return bank


class ExternalForecaster(Forecaster):
    def __init__(self):
        super().__init__()
        native_forecast = self.spatial.engine.forecast

        def capture(x):
            self.last_bank = native_forecast(x)
            return self.last_bank

        self.spatial.engine.forecast = capture
        self.states = {}
        old = read_json(PARALLEL / "receipt.json")["parameters"]["motion_parallel"]
        for s in self.seed:
            f = TIMING / "reflection" / str(s)
            p = TIMING / "recurrence" / str(s)
            rec = read_json(f / "training.json")["head"]
            par = read_json(p / "training.json")["model"]
            self.states[s] = {
                "rec_reflected": restore("motion_support", 600, f, {"heads": {"motion_support": rec}}),
                "par_aligned": restore("parallel", 600, PARALLEL / "motion_parallel" / str(s),
                                       {"heads": {"parallel": old[str(s)]}}),
                "par_reflected": restore("parallel", 600, p, {"heads": {"parallel": par}}),
            }

    @torch.no_grad()
    def __call__(self, x, rate):
        common, candidates = super().__call__(x, rate)
        context = self.last_bank
        self.last_bank = None
        index = pd.DataFrame(dict(rate=[rate]*len(x), dx=self.spatial.dx, dy=self.spatial.dy, dt=.02*rate))
        with torch.enable_grad():
            anchor = self.spatial.predict(x, context["midpoint"], index, context["native"])
        bank = dict(x=x, native=context["native"], hindcast=short_issues(x, self.helper), **{BASE: anchor})
        reflected, proof = reflect(bank)
        parallel = transformed(bank, index, "motion_parallel", {})
        parallel_reflected = dict(parallel, native=reflected["native"])
        for s, state in self.states.items():
            ordinary = self.seed[s].motion
            update = {
                "rec_aligned": predict(ordinary, bank, index, "motion_support"),
                "rec_reflected": predict(state["rec_reflected"], reflected, index, "motion_support"),
                "par_aligned": predict(state["par_aligned"], parallel, index, "parallel"),
                "par_reflected": predict(state["par_reflected"], parallel_reflected, index, "parallel"),
            }
            assert all(torch.isfinite(z).all() for z in update.values())
            candidates[str(s)].update({k: v.cpu() for k, v in update.items()})
        assert self.spatial.engine.steps == TIMES and self.spatial.engine.reference.denoises == len(x)*4
        return common, candidates, proof


def validate_issue(path):
    receipt = read_json(ISSUE)
    pins = {"registration": REGISTRATION, "models": LOCK, "code": Path(__file__),
            "issued_tensor": path, "issued": HERE / "issued.csv"}
    assert all(receipt[k] == sha_file(p) for k, p in pins.items())
    assert receipt["native_steps"] == TIMES and receipt["native_denoises"] == receipt["windows"]*4
    assert receipt["labels_read"] == 0
    return receipt


def case_paths(case, registered):
    file = CASES_DIR / f"{case}_registration.json"
    tag = sha_file(file)[:20]
    assert registered["bindings"]["archive"]["name"].endswith(f"{case}.npz")
    return CACHE / f"case-{case}-{tag}.pt", CASES_DIR / f"{case}_issue.json"


def validate_case(case, archive, receipt):
    bound = read_json(receipt)
    assert bound["tensor"] == sha_file(archive) and bound["code"] == sha_file(Path(__file__))
    assert bound["registration"] == sha_file(CASES_DIR / f"{case}_registration.json")
    assert bound["native_steps"] == TIMES and bound["native_denoises"] == 4*bound["windows"]
    return bound


def issue_case(case, contract, forecaster):
    result, receipt = case_paths(case, contract)
    if receipt.exists():
        validate_case(case,result,receipt)
        return
    raw = CACHE / contract["bindings"]["archive"]["name"]
    assert sha_file(raw,"md5") == contract["bindings"]["archive"]["md5"]
    ledger, x_store, common_store, seed_store = [], [], [], []
    records = contract["registered_runs"]
    x_groups = [records[i:i+2] for i in range(0,len(records),2)]
    for group in x_groups:
        fields = [velocity(raw,r,"observed") for r in group]
        obs = torch.stack([x for x,_ in fields])*VELOCITY_RATIO
        torch.cuda.synchronize()
        started = perf_counter()
        base, learned, audit = forecaster(obs.cuda(),2)
        torch.cuda.synchronize()
        latency = (perf_counter()-started)*1000
        for r,xi,(_,mask),native in zip(group,obs,fields,base["native"]):
            ledger.append(dict(r,x_sha256=fingerprint(xi),native_sha256=fingerprint(native),
                               observed_valid_area=float(mask.float().mean()),batch_ms=latency,batch_size=len(obs),**audit))
        x_store.append(obs)
        common_store.append(base)
        seed_store.append(learned)
    common = {k: torch.cat([d[k] for d in common_store])/VELOCITY_RATIO for k in common_store[0]}
    seeded = {s:{k:torch.cat([d[s][k] for d in seed_store])/VELOCITY_RATIO for k in seed_store[0][s]}
              for s in seed_store[0]}
    save(dict(x=torch.cat(x_store),shared=common,predictions=seeded,rows=ledger),result)
    write(receipt,dict(code=sha_file(Path(__file__)),models=sha_file(LOCK),
          registration=sha_file(CASES_DIR/f"{case}_registration.json"),tensor=sha_file(result),windows=len(ledger),
          native_steps=TIMES,native_denoises=len(ledger)*4,labels_read=0,
          observation_hashes=[r["x_sha256"] for r in ledger]))
    print(case,len(ledger),"windows issued",flush=True)


def join_cases(contracts):
    registered = registration()
    issued, label = paths()
    if ISSUE.exists():
        validate_issue(issued)
        return
    assert not label.exists()
    parts, ledger, denoises = [], [], 0
    known = known_frame_bank()
    previous = defaultdict(set)
    for case in CASES:
        archive, mark = case_paths(case,contracts[case])
        stamp = validate_case(case,archive,mark)
        part = torch.load(archive,map_location="cpu",weights_only=False)
        denoises += stamp["native_denoises"]
        for row,x in zip(part["rows"],part["x"]):
            frames = fingerprints(x)
            older = collisions(frames,known)
            within = {k:v for k,v in collisions(frames,previous).items() if k!=row["file"]}
            for key in frames:
                previous[key].add(row["file"])
            ledger.append(dict(row,against_source=str(older),against_other_originals=str(within),
                               has_collision=bool(older or within)))
        parts.append(part)
    for expected,row in zip(registered["registered_runs"],ledger):
        assert all(row[k]==v for k,v in expected.items())
    assert len(ledger)==len(registered["registered_runs"]) and denoises==4*len(ledger)
    common = {k:torch.cat([p["shared"][k] for p in parts]) for k in parts[0]["shared"]}
    keys = parts[0]["predictions"]
    seeded = {s:{k:torch.cat([p["predictions"][s][k] for p in parts]) for k in keys[s]} for s in keys}
    x = torch.cat([p["x"] for p in parts])
    ledger_path = HERE / "issued.csv"
    pd.DataFrame(ledger).to_csv(ledger_path,index=False)
    save(dict(x=x,shared=common,predictions=seeded,rows=ledger),issued)
    write(ISSUE,dict(code=sha_file(Path(__file__)),registration=sha_file(REGISTRATION),models=sha_file(LOCK),
                     issued_tensor=sha_file(issued),issued=sha_file(ledger_path),native_steps=TIMES,
                     native_denoises=denoises,windows=len(ledger),cases=len(parts),labels_read=0,
                     strict_denoises=0,shared_across_seeds=True,reported_prediction_units="external m/s"))


def issue(cases):
    configure()
    contracts = {c:case_registration(c) for c in cases}
    engine = ExternalForecaster()
    for case,contract in contracts.items():
        issue_case(case,contract,engine)
    if set(cases)==set(CASES):
        join_cases(contracts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases",nargs="+",choices=CASES,default=CASES)
    issue(p.parse_args().cases)
