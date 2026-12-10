"""Issue frozen endpoint pairs from locked training and already-opened Native caches."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from assembled_packets import load_common
from audit_coverage import write
from context_data import SIGNED
from dataset_v5 import LOCAL
from episode_data import Support
from fit_coverage import DIRECT, OUT as PREVIOUS, SEED, frozen_inputs, load_head
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from fit_training_clock import ORDER, OUT as CLOCK
from history_basis import XOnlyCenter
from infer_clock import history_packet
from infer_staged_phase import pack
from kinematics_data import digest
from preflight_sim_source import load as registered_cache, read as verify_cache
from prepare_members import hash_array
from register_state_source import OUT as ROSTER
from revision_data import Context
from score_fixed_blend import BLEND, OUT as PRIOR_BLEND
from strict_motion import MOTION

HERE = Path(__file__).resolve().parent
OUT = HERE / "issued"
CACHE = LOCAL / "staged_blend_state"
REQUIRED = ("x", "y", "b", "v", "simple")
KEY = ("x", "y", "h", "n", "native", "simple", "direct", "signed", "motion", "rate")
METADATA = ["domain", "panel", "file", "member", "origin", "rate", "phase", "role", "stratum", "input_sha256", "target_sha256", "fold"]


def new_source():
    info = trusted(ROSTER, "registered.csv.gz")
    r = pd.read_csv(ROSTER/"registered.csv.gz", low_memory=False)
    valid, identity = registered_cache("sim_fit")
    indexed = {m["cache"]: (path, m) for path, m in valid}
    assert len(r) == info["windows"] == 1040
    assert not r[["matched_window", "matched_distinct_nonuniform_frames"]].to_numpy().any()
    source = []
    for name, q in r.groupby("cache"):
        path, manifest = indexed[name]
        assert q.cache_hash.nunique() == 1 and q.cache_hash.iloc[0] == manifest["sha256"]
        frozen = verify_cache(path, manifest)
        values = {k: torch.stack([frozen[k][i] for i in q.case_index]) for k in REQUIRED}
        assert len(q) == len(values["x"])
        for key, field in (("x", "input_sha256"), ("y", "target_sha256")):
            assert q[field].tolist() == [hash_array(v.contiguous()) for v in values[key]]
        source.append((q,values))
    roster = pd.concat([q for q, _ in source], ignore_index=True)
    rows = roster.assign(panel=roster.domain, phase="source_registered",role="fit",stratum="registered",member=0)
    return rows, {k:torch.cat([p[k] for _,p in source]) for k in REQUIRED}, identity


@torch.inference_mode()
def read_native(p,head):
    idx=torch.arange(len(p.anchor),device=p.anchor.device)
    return torch.cat([head(p,j,DIRECT)[0].cpu() for j in idx.split(12)])


@torch.inference_mode()
def issue_source(rows, raw):
    context,h,aux=Context(),XOnlyCenter(),Support()
    assert h.issue.native is None
    result=[]
    head=None
    for j in np.array_split(np.arange(len(rows)),(len(rows)+47)//48):
        r=rows.iloc[j]
        cache={k:raw[k][j] for k in ("x","b","v","simple")}
        assert set(cache)=={"x","b","v","simple"}
        f=frozen_inputs(cache,context,h,aux)
        actual=pack(r,f)
        if head is None:
            head=load_head(actual,CLOCK/str(SEED)/ORDER[2],480)
        # The historical endpoint uses only fields whose issue starts at X.
        from fit_wide_history import FIRST, FIRST_NATIVE_TEST, SCHEDULE, already_calibrated, pure_views
        from prepare_initial_field import model_from
        xonly={k:f[k] for k in ("x","error","strict_history")}
        view=pure_views(r,xonly,SCHEDULE/str(SEED))
        pure=model_from(FIRST_NATIVE_TEST/str(SEED)/"history_only",view[-2].shape[1])
        trusted(FIRST,"scalar_profile.csv")
        c=pd.read_csv(FIRST/"scalar_profile.csv").coefficient.to_numpy()
        history=already_calibrated(view,pure,c).anchor.cpu()
        q=actual.features.phase
        result.append(dict(x=cache["x"],y=raw["y"][j],h=history,n=read_native(actual,head),
                           native=cache["b"],simple=cache["simple"],direct=cache["v"],
                           signed=(q.support[SIGNED].sinh()*q.scale).cpu(),
                           motion=(q.support[MOTION].sinh()*q.scale).cpu(),
                           rate=torch.from_numpy(r.rate.to_numpy(dtype=np.float32))))
        if len(result)%5==0:
            print("registered forecast packets",len(result),flush=True)
    return {k:torch.cat([v[k] for v in result]) for k in KEY}


def source_check(r,f):
    assert r.groupby(["domain","file"]).fold.nunique().eq(1).all()
    assert len(f["x"])==len(r)
    for k in KEY:
        assert len(f[k])==len(r) and f[k].isfinite().all(),k
    torch.testing.assert_close(f["signed"].norm(dim=1),f["motion"].norm(dim=1),atol=8e-7,rtol=3e-6)


@torch.inference_mode()
def replay():
    _,_,_,_,held,opened,identity=load_common(PREVIOUS)
    history,aux=XOnlyCenter(),Support()
    rows,record,net=[],[],None
    for r,b,p in (*held,*opened):
        if net is None:
            net=load_head(p,CLOCK/str(SEED)/ORDER[2],480)
        x=p.features.x.cpu()
        h=history_packet(x,r,history,aux).anchor.cpu()
        n=read_native(p,net)
        q=p.features.phase
        meta=r.copy()
        meta["fold"]=-1
        rows.append(meta)
        record.append(dict(x=x,y=b["y"],h=h,n=n,signed=(q.support[SIGNED].sinh()*q.scale).cpu(),
                           motion=(q.support[MOTION].sinh()*q.scale).cpu(),rate=torch.from_numpy(r.rate.to_numpy(dtype=np.float32))))
    v={k:torch.cat([q[k] for q in record]) for k in record[0]}
    r=pd.concat(rows,ignore_index=True)
    trusted(PRIOR_BLEND,"physical_leads.csv.gz")
    before=pd.read_csv(PRIOR_BLEND/"physical_leads.csv.gz",low_memory=False).query("seed==@SEED and arm==@BLEND")
    key=["domain","panel","file","origin","rate","input_sha256"]
    value=((v["h"]+v["n"])*.5-v["y"]).square().mean((1,2,3,4)).numpy()
    report=r[key].assign(mse_current=value).merge(before.groupby(key).mse.mean().reset_index(),on=key,validate="one_to_one")
    assert len(report)==len(r)
    np.testing.assert_allclose(report.mse_current,report.mse,atol=3e-8,rtol=5e-5)
    return r,v,identity,float(abs(report.mse_current-report.mse).max())


def run(kind):
    setup()
    torch.manual_seed(SEED)
    root=OUT/kind
    root.mkdir(parents=True,exist_ok=True)
    CACHE.mkdir(parents=True,exist_ok=True)
    path=CACHE/f"{kind}.pt"
    if (root/"receipt.json").exists() and path.exists():
        assert trusted(root,"roster.csv.gz")["pack_sha256"]==digest(path)
        return
    if kind=="source":
        r,raw,identity=new_source()
        f=issue_source(r,raw)
        source_check(r,f)
        gap=None
    else:
        r,f,identity,gap=replay()
    row_fields=[k for k in METADATA if k in r]
    assert not r[["domain","panel","file","member","origin","rate","input_sha256"]].duplicated().any()
    r[row_fields].to_csv(root/"roster.csv.gz",index=False,compression=GZIP)
    part=path.with_suffix(".part")
    torch.save(f,part)
    part.replace(path)
    head=CLOCK/str(SEED)/ORDER[2]
    save(root,code=digest(Path(__file__)),protocol=digest(HERE/"PROTOCOL.md"),seed=SEED,kind=kind,identity=identity,
         source_registration=digest(ROSTER/"receipt.json"),forecast_checkpoint=digest(head/"step480.pt"),
         native_weight=digest(CLOCK.parent/"source_clock"/"receipt.json"),pack_sha256=digest(path),
         windows=len(r),files=r[["domain","file"]].drop_duplicates().shape[0],
         archived_max_abs_mse_difference=gap,new_native_denoises=0,new_confirmation_opened=0)


def load_issued(kind):
    root=OUT/kind
    receipt=trusted(root,"roster.csv.gz")
    path=CACHE/f"{kind}.pt"
    assert receipt["pack_sha256"]==digest(path)
    rows=pd.read_csv(root/"roster.csv.gz",low_memory=False)
    stack=torch.load(path,map_location="cpu",weights_only=True)
    assert len(rows)==len(stack["y"])
    return rows,stack,digest(root/"receipt.json")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--kind",choices=("source","development"),default="source")
    opts=cli.parse_args()
    run(opts.kind)
