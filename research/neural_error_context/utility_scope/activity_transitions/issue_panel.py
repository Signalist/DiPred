"""Issue independently on the frozen observed transition panel, then read targets."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import h5py
import pandas as pd
import torch

from cadence_data import lock
from history_basis import HISTORY_STATE, native_defaults
from kinematics_data import device, digest, physical
from revision_data import REFS, ReferenceIssue
from revision_refs import compare_simple
from state_data import OUT as STATE
from utility_scope.activity_transitions.register import REG, cases, clock, content, velocity


HERE = Path(__file__).resolve().parent
CACHE = Path(os.getenv("DIPRED_ACTIVITY_TRANSITION_CACHE","/tmp/dipred-activity-transition-v1"))
RESULT = HERE/"panel"
BANK = ("history_earlier","history_fforma","history_empirical")


def take_list():
    meta = json.loads((REG/"receipt.json").read_text())
    assert meta["origins"]==digest(REG/"origins.csv")
    assert not meta["future_velocities_read_for_registration"] and not meta["forecasts_read_for_registration"]
    return pd.read_csv(REG/"origins.csv",float_precision="round_trip"),meta


def identity(meta):
    old = json.loads((STATE/"cache.json").read_text())
    cover = {}
    for role in ("fit","source_selection","train","valid"):
        cover[role] = lock(role)
    return dict(code=digest(Path(__file__)),origins=meta["origins"],registered_source=meta["measured_manifest"],
                registered_expanded=meta["expanded_ledger"],source_weights=old["files"],
                point_issue_timesteps=old["sampler"],history_state=digest(HISTORY_STATE),combinations=cover,
                no_confirmations=True)


def path(identity_):
    key = hashlib.sha256(json.dumps(identity_,sort_keys=True).encode()).hexdigest()[:20]
    return CACHE/f"issue_{key}.pt"


def read_selected(grouped,index,lo,hi):
    result = [None]*len(grouped)
    hashes = [None]*len(grouped)
    by = ["phase","domain","file","member"]
    for key,rows in grouped.groupby(by,sort=False):
        case = index[key]
        with h5py.File(case["path"],"r") as file:
            times = clock(file,case)
            for n,row in rows.iterrows():
                origin = int(row.origin)
                assert times[origin+19]==row.observed_at and times[origin+39]==row.last_target_at
                x = velocity(file,case,origin+lo,origin+hi).transpose(0,1).contiguous()
                assert x.shape==(2,20,32,64) and x.isfinite().all()
                result[n] = x
                hashes[n] = content(x)
    assert all(x is not None for x in result)
    return torch.stack(result),hashes


@torch.inference_mode()
def issue_panel(args):
    table,registration = take_list()
    code = identity(registration)
    cache = path(code)
    summary = args.output/"issue.json"
    if cache.is_file() and summary.is_file():
        stamp = json.loads(summary.read_text())
        assert stamp["cache"]==cache.name and stamp["cache_sha"]==digest(cache)
        print("Verified existing activity issue archive",cache.name,flush=True)
        return
    device()
    native_defaults()
    raw = {tuple(r[k] for k in ("phase","domain","file","member")):r for r in cases()}
    x,xsha = read_selected(table,raw,0,20)
    assert xsha==table.history_sha.tolist()
    net = ReferenceIssue()
    per_field = {k:[] for k in (*REFS,*BANK)}
    denoises = 0
    for obs in x.split(6):
        current = obs.cuda().contiguous()
        fields = net(current)
        assert net.denoises==4*len(obs)
        denoises += net.denoises
        regular,earlier,family,_ = net.history(current)
        assert torch.equal(physical(regular),fields["strong_state_history"])
        fields.update(history_earlier=physical(earlier),history_fforma=physical(family["fforma6"]),
                      history_empirical=physical(family["empirical"]))
        for k,value in fields.items():
            assert value.isfinite().all() and value.shape==current.shape
            per_field[k].append(value.cpu())
    assert denoises==4*len(x)
    y,ysha = read_selected(table,raw,20,40)
    table["target_sha"] = ysha
    cross = table.phase.eq("fit")
    assert set(table[cross].target_sha).isdisjoint(table[~cross].target_sha)
    data = {k:torch.cat(v).cuda() for k,v in per_field.items()}
    data["x"] = x.cuda()
    compare_simple(data)
    payload = dict(x=x,y=y,rows=table.where(pd.notnull(table),None).to_dict("records"),
                   **{k:v.cpu() for k,v in data.items() if k!="x"})
    CACHE.mkdir(parents=True,exist_ok=True)
    args.output.mkdir(parents=True,exist_ok=True)
    tmp = cache.with_suffix(f".{os.getpid()}.tmp")
    torch.save(payload,tmp)
    tmp.replace(cache)
    table.to_csv(args.output/"issued_origins.csv",index=False)
    summary.write_text(json.dumps(dict(
        identity=code,cache=cache.name,cache_sha=digest(cache),issued_rows_sha=digest(args.output/"issued_origins.csv"),
        total_denoises=denoises,windows=len(x),denoises_per_window=4,confirmed_original_files_opened=0,
        forecasts_computed_before_target_reads=True,
    ),indent=2)+"\n")
    print("Issued",len(x),"independent native windows on the registered activity pairs.",flush=True)


def load_panel(root=RESULT):
    r = json.loads((root/"issue.json").read_text())
    cache = CACHE/r["cache"]
    assert digest(cache)==r["cache_sha"]
    assert r["identity"]["origins"]==digest(REG/"origins.csv")
    data = torch.load(cache,map_location="cpu")
    rows = pd.DataFrame(data.pop("rows"))
    return rows,{k:v.cuda() for k,v in data.items()},r


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=RESULT)
    issue_panel(p.parse_args())
