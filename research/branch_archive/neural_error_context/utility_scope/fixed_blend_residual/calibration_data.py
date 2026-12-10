"""Provide the fixed external-cohort fields and matched new calibration originals."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from fit_conditional_writes import OUT as ADDITIVE,predict
from fit_mixed_piv import base_meta,subset
from fit_phase import trusted
from piv_bridge import CACHE,OUT as BRIDGE,SPLITS,loaded_bridge
from stage_refinement_fields import HERE,OUT as SOURCE,PREVIOUS,filestamp,trusted_bank

from refinement_net import build

sys.path.insert(0,str(PREVIOUS))
from specialist_envelope import vec_sha

SERIES=("measured_original","measured_expanded")

def source():
    fresh,fact=trusted_bank("predictions")
    obs,note=trusted_bank("target")
    assert note["depends_on_forecast"]==filestamp(SOURCE/"predictions.json")
    a=json.loads((SOURCE/"target_disjoint.json").read_text())
    assert a["target_receipt"]==filestamp(SOURCE/"target.json")
    assert fresh["rows"]==obs["rows"] and not fact["future_values_read"]
    for k in ("hash_file","local_file"):
        filename="target_frame_audit.csv" if k=="hash_file" else "target_tile_audit.csv"
        assert a[k]==filestamp(SOURCE/filename)
    return fresh,obs,a


def source_fold(fold,seed):
    p,target,audit=source()
    ids=np.array(audit["admitted_rows"])
    meta=pd.DataFrame(p["rows"])
    allowed=ids[~meta.group.iloc[ids].isin(SPLITS[fold]).to_numpy()]
    rows=meta.iloc[allowed].reset_index(drop=True)
    assert rows.file.nunique()>=6 and not rows.group.isin(SPLITS[fold]).any()
    k=f"{seed}/{fold}"
    q=p["raw"]
    pack=build(q["x"][allowed],q["signed"][allowed],rows.rate.to_numpy(),q["native"][allowed],
               p["specialist"][k][allowed],p["additive"][k][allowed])
    return rows,pack,target["y"][allowed].cuda(),allowed


def held_archive():
    from dataset_v5 import LOCAL

    known=PREVIOUS/"specialist_envelope"
    issue=json.loads((known/"export.json").read_text())
    path=LOCAL/"mixed_piv_state"/issue["cache"]
    assert filestamp(path)==issue["sha256"] and filestamp(known/"specialist_roster.csv")==issue["roster"]
    strong=torch.load(path,map_location="cpu",weights_only=True)
    keyed=pd.read_csv(known/"specialist_roster.csv")
    seal=trusted(BRIDGE,"roster.csv.gz")
    raw=CACHE/seal["cache"]
    assert filestamp(raw)==seal["cache_sha256"]
    z=torch.load(raw,map_location="cpu",weights_only=True)["raw"]
    return strong,keyed,z


def held_fold(fold,seed,cache):
    p,book,z=cache
    m,features,y,refs,_=loaded_bridge(fold)
    scope=SERIES[1] if fold==3 else SERIES[0]
    ids=np.flatnonzero(m.panel.eq(scope)&m.group.isin(SPLITS[fold]))
    current=base_meta(m.iloc[ids].copy()).assign(scope=scope,member=0,role="validation",
              x_bytes=[vec_sha(t) for t in z["x"][ids]],y_bytes=[vec_sha(t) for t in y[ids]],
              native_bytes=[vec_sha(t) for t in z["native"][ids]])
    table=book[book.scope.eq(scope)&book.fold.eq(fold)&book.seed.eq(seed)].reset_index(names="registry_index")
    keys=["scope","file","origin","rate","x_bytes","y_bytes","native_bytes"]
    pairing=current.merge(table,on=keys,validate="one_to_one")
    assert len(pairing)==len(current)==len(table)
    assert pairing.input_sha256.tolist()==current.input_sha256.tolist()
    measured=p[pairing.registry_index.to_numpy()]
    w=ADDITIVE/str(seed)/str(fold)/"local_additive"/"step1440.pt"
    additive,_,_=predict(subset(features,ids),"local_additive",w)
    native=z["native"][ids]
    packed=build(z["x"][ids],z["signed"][ids],current.rate.to_numpy(),native,measured,additive)
    truth=y[ids]
    indic=m.index[m.panel.eq(scope)].to_numpy()
    pick=np.searchsorted(indic,ids)
    assert np.array_equal(indic[pick],ids)
    baseline=dict(motion_specialist=measured,native_additive=additive,native=native,frozen_split=features.centre[ids],
                  **{k:refs[scope][k][pick] for k in ("simple_refit","ordinary_ridge") if k in refs[scope]})
    return scope,current,packed,truth,baseline
