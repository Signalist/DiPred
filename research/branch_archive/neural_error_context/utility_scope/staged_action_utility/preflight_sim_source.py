"""Register already authorized wider training sources before consuming them in a fit."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from dataset_v5 import LOCAL, ROOT
from fit_dynamic import setup
from fit_phase import GZIP, save
from fit_shear_transfer import banks
from kinematics_data import digest
from prepare_members import hash_array
from state_data import CHECKPOINT

HERE=Path(__file__).resolve().parent
OUT=HERE/"sim_source_preflight"


def load(role):
    source=ROOT/f"{role}_cache.json"
    lineage=ROOT/f"{role}_lineage.json"
    j=json.loads(source.read_text())
    h=json.loads(lineage.read_text())
    assert digest(CHECKPOINT)==j["DiPred"] and j["sampler"]==[99,66,33,0]
    good={(x["domain"],x["file"]) for x in h["files"] if x["unique"]}
    return [(LOCAL/role/r["cache"],r) for r in j["records"] if (r["domain"],r["file"]) in good],{
        "cache":digest(source),"lineage":digest(lineage),"weights":j["DiPred"]}


def read(path,item):
    assert digest(path)==item["sha256"]
    values=torch.load(path,map_location="cpu",weights_only=True)
    for k in ("x","y"):
        assert hash_array(values[k])==item[k+"_sha256"]
        assert values[k].ndim==5 and values[k].shape[1:]==(2,20,32,64)
        assert np.isfinite(values[k].numpy()).all()
    return values


def enough(frame):
    # Treat a spatially uniform physical frame as nonidentifying. Do not
    # require exactly zero velocity for a physical flow frame to be uniform.
    span=frame.amax((1,2))-frame.amin((1,2))
    return span.abs().max().item()>1e-9


def protected(it):
    ident=set()
    for field in it:
        x=field.transpose(1,2).contiguous()
        for batch in x:
            for frame in batch:
                if enough(frame):
                    ident.add(hash_array(frame.contiguous()))
    return ident


def registry():
    OUT.mkdir(exist_ok=True)
    numbered,source=load("sim_fit")
    previous,opened=load("replication")
    old_records={(r["domain"],r["file"]) for _,r in previous}
    assert len(old_records)==50
    assert not old_records.intersection((r["domain"],r["file"]) for _,r in numbered)
    _,rows,base,held,_,_,current=banks()
    deny_x=set(rows.input_sha256)
    deny_y=set(rows.target_sha256)
    deny_frames=protected((base["x"],base["y"]))
    for r,f in held:
        deny_x.update(r.input_sha256)
        deny_y.update(r.target_sha256)
        deny_frames.update(protected((f["x"],f["y"])))
    for file,meta in previous:
        v=read(file,meta)
        for key,present in (("x",deny_x),("y",deny_y)):
            present.update(hash_array(z.contiguous()) for z in v[key])
        deny_frames.update(protected((v["x"],v["y"])))
    registered,seen=[],set()
    for file,m in numbered:
        z=read(file,m)
        assert len(m["origins"])==len(z["x"])==len(z["y"])
        for i,(x,y,o) in enumerate(zip(z["x"],z["y"],m["origins"])):
            xh,yh=hash_array(x.contiguous()),hash_array(y.contiguous())
            ident=(m["domain"],m["file"],m["rate"],o)
            assert ident not in seen
            seen.add(ident)
            cross=protected((x[None],y[None])).intersection(deny_frames)
            registered.append(dict(domain=m["domain"],file=m["file"],group=m["group"],origin=o,rate=m["rate"],
                                   dt=m["dt"],cache=m["cache"],case_index=i,cache_hash=m["sha256"],
                                   input_sha256=xh,target_sha256=yh,
                                   matched_window=xh in deny_x or yh in deny_y,matched_distinct_nonuniform_frames=len(cross),
                                   eligible=xh not in deny_x and yh not in deny_y and not cross))
    r=pd.DataFrame(registered)
    r.to_csv(OUT/"registered.csv.gz",index=False,compression=GZIP)
    domains=r.groupby("domain").agg(originals=("file","nunique"),windows=("eligible","size"),eligible_windows=("eligible","sum"))
    domains["eligible_originals"]=r[r.eligible].groupby("domain").file.nunique()
    domains.to_csv(OUT/"summary.csv")
    save(OUT,code=digest(Path(__file__)),source=source,current=current,opened=opened,
         manifests_only_for_reservations=True,new_weights_fit=False,no_reserved_velocity_opened=True,
         new_native_denoises=0,new_confirmation_opened=0)
    print(domains.to_string(),flush=True)


if __name__=="__main__":
    setup()
    registry()
