"""Compile exactly the prior frozen split from cached measurements and forecasts."""

from pathlib import Path
import os

import numpy as np
import pandas as pd
import torch

from audit_coverage import write
from blend_data import read_native
from blend_state_model import build
from context_data import SIGNED
from dataset_v5 import LOCAL
from episode_data import Support
from fit_anchor import packet
from fit_coverage import frozen_inputs, load_head
from fit_dynamic import setup
from fit_history_action import history_batch
from fit_phase import GZIP, save, trusted
from fit_training_clock import ORDER, OUT as CLOCK
from fit_wide_history import FIRST, FIRST_NATIVE_TEST, SCHEDULE, already_calibrated, pure_views
from history_basis import XOnlyCenter
from infer_staged_phase import pack
from issue_anchor import data, locks, predict, released_folders
from kinematics_data import digest
from prepare_initial_field import model_from
from prepare_members import hash_array
from revision_data import Context
from split_field_net import inputs
from split_state_data import FROZEN, PRIOR, frozen_fields
from strict_motion import MOTION

HERE = Path(__file__).resolve().parent
EXPORT = HERE / "measured_export"
CACHE = LOCAL / "mixed_piv_state"
OUT = HERE / "bridge"
SPLITS = ((1781,9000),(3562,8062),(4406,6281),(2625,5343,7125,9843))
TAGS = (0,1,2,3,"deployment")
PANELS = ("source_new","measured_original","measured_expanded")


def load():
    receipt=trusted(EXPORT,"source_new.csv")
    path=CACHE/receipt["cache"]
    assert digest(path)==receipt["cache_sha256"]
    # The local archive has verified provenance and contains signed timestamp metadata.
    bank=torch.load(path,map_location="cpu",weights_only=False)
    assert tuple(bank)==("measured_original","measured_expanded","source_new")
    return bank,digest(EXPORT/"receipt.json")


@torch.inference_mode()
def common(rows,raw):
    assert set(raw)=={"x","b","v","simple"}
    context,h,aux=Context(),XOnlyCenter(),Support()
    assert h.issue.native is None
    velocities=[]
    model=front=None
    previous=FIRST_NATIVE_TEST/str(FROZEN)/"history_only"
    trusted(FIRST,"scalar_profile.csv")
    c=pd.read_csv(FIRST/"scalar_profile.csv").coefficient.to_numpy()
    for j in np.array_split(np.arange(len(rows)),max(1,(len(rows)+35)//36)):
        cache={k:raw[k][j] for k in raw}
        r=rows.iloc[j]
        f=frozen_inputs(cache,context,h,aux)
        q=pack(r,f)
        if model is None:
            model=load_head(q,CLOCK/str(FROZEN)/ORDER[2],480)
        v=pure_views(r,{k:f[k] for k in ("x","error","strict_history")},SCHEDULE/str(FROZEN))
        if front is None:
            front=model_from(previous,v[-2].shape[1])
        history=already_calibrated(v,front,c).anchor.cpu()
        phase=q.features.phase
        velocities.append(dict(x=cache["x"],h=history,n=read_native(q,model),native=cache["b"],
                               signed=(phase.support[SIGNED].sinh()*phase.scale).cpu(),
                               motion=(phase.support[MOTION].sinh()*phase.scale).cpu(),
                               rate=torch.from_numpy(r.rate.to_numpy(dtype=np.float32))))
    return {k:torch.cat([v[k] for v in velocities]) for k in velocities[0]}


def numeric_parity():
    r,old,identity=data("source")
    ids=np.r_[22:28,160:166]
    raw={k:old[previous][ids] for k,previous in (("x","x"),("b","native"),("v","direct"),("simple","simple"))}
    p=common(r.iloc[ids],raw)
    bounds={}
    for k in ("h","n","signed","motion"):
        actual=old[k][ids]
        difference=(p[k]-actual).abs()
        assert float(difference.square().mean().sqrt())<3e-6,(k,float(difference.max()))
        bounds[k]=dict(rms=float(difference.square().mean().sqrt()),max=float(difference.max()))
    return dict(paired_inputs=r.iloc[ids].input_sha256.tolist(),bounds=bounds,numeric_source=identity)


def frozen_io_tag(raw):
    p,h=build(raw),history_batch(raw)
    ids=np.arange(len(raw["x"]))
    ready={}
    for fold in TAGS:
        w=released_folders(fold)
        book=predict(p,h,w,ids)
        state=packet(raw,book)
        root=PRIOR/str(FROZEN)/str(fold)
        c=frozen_fields(state,root,ids).cpu()
        ready[str(fold)]=dict(h=book["h"].cpu(),centre=c)
    return ready


def frame_clock(x,y,rows):
    for _,g in rows.groupby(["file","boundary"]):
        assert g.rate.tolist()==[1,2] or g.rate.tolist()==[2,1]
        j,k=g.sort_values("rate").index.tolist()
        assert torch.equal(x[j,:,-1],x[k,:,-1])
        assert torch.equal(x[j,:,1::2],x[k,:,-10:])
        assert torch.equal(y[j,:,1::2],y[k,:,:10])


def run():
    bank,source=load()
    if (OUT/"receipt.json").exists():
        record=trusted(OUT,"roster.csv.gz")
        assert digest(CACHE/record["cache"])==record["cache_sha256"] and record["measured_input"]==source
        return
    provenance=numeric_parity()
    meta,inputs_,velocity,targets,reference=[],[],[],[],{}
    for name in PANELS:
        z=bank[name]
        rows=pd.DataFrame(z["rows"])
        frame_clock(z["x"],z["y"],rows)
        r=rows.assign(panel=name,input_sha256=[hash_array(v.contiguous()) for v in z["x"]],
                      target_sha256=[hash_array(v.contiguous()) for v in z["y"]])
        assert not r.input_sha256.duplicated().any()
        meta.append(r)
        inputs_.append(z["x"])
        targets.append(z["y"])
        velocity.append({k:z["refs"][q] for k,q in (("b","native"),("v","strong_direct"),("simple","simple_refit"))})
        reference[name]={k:v for k,v in z["refs"].items() if k in ("measured_mean","native","simple_refit","strong_direct",
                                                                "full_ensemble","ordinary_ridge","empirical")}
    rows=pd.concat(meta,ignore_index=True)
    obs={"x":torch.cat(inputs_),**{k:torch.cat([p[k] for p in velocity]) for k in ("b","v","simple")}}
    raw=common(rows,obs)
    print("All measured point inputs assembled from issued Native forecasts",len(rows),flush=True)
    frozen=frozen_io_tag(raw)
    cache=CACHE/"measured_frozen_features.pt"
    part=cache.with_suffix(f".{os.getpid()}.part")
    bundle=dict(raw=raw,y=torch.cat(targets),views=frozen,reference=reference)
    torch.save(bundle,part)
    part.replace(cache)
    OUT.mkdir(exist_ok=True)
    rows.to_csv(OUT/"roster.csv.gz",index=False,compression=GZIP)
    write(OUT/"parity.json",provenance)
    info={str(j):{**locks(released_folders(j)),**{k:digest(PRIOR/str(FROZEN)/str(j)/k/"step480.pt")
                                                   for k in ("scalar_mix","native_free","observation_only")}} for j in TAGS}
    save(OUT,measured_input=source,cache=cache.name,cache_sha256=digest(cache),outputs=info,
         identity=digest(Path(__file__)),cadences_seconds=[.02,.04],masks="entire existing finite projected grid",
         windows=len(rows),new_native_denoises=0,new_confirmation_opened=0)
    print("Frozen measured bridge prepared and numeric parity verified",flush=True)


def loaded_bridge(tag):
    proof=trusted(OUT,"roster.csv.gz")
    f=CACHE/proof["cache"]
    assert digest(f)==proof["cache_sha256"]
    a=torch.load(f,map_location="cpu",weights_only=True)
    m=pd.read_csv(OUT/"roster.csv.gz",low_memory=False)
    z=a["views"][str(tag)]
    p=inputs(a["raw"]["x"],a["raw"]["signed"],a["raw"]["rate"],z["h"],a["raw"]["native"],z["h"],z["centre"])
    return m,p,a["y"].cuda(),a["reference"],digest(OUT/"receipt.json")


if __name__=="__main__":
    setup()
    run()
