"""Read proof-bound numerical and measured reference pairs without new forecasts."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from coverage_data import frame_hash
from field_data import archive, development, fixed_space
from fit_phase import trusted
from innovation_packets import numeric_inputs
from piv_bridge import CACHE as BRIDGE_CACHE, OUT as BRIDGE
from stage_refinement_fields import filestamp


HERE=Path(__file__).resolve().parent
SIZE=("file","group","rate","boundary","origin")
REFERENCES=("native","simple_refit","prior_final","strong_state_history","strong_direct","ordinary_logit",
            "ordinary_ridge","fforma6","empirical","persistence","past_mean","full_ensemble","measured_mean")


@dataclass
class Packet:
    meta: pd.DataFrame
    obs: torch.Tensor
    target: torch.Tensor
    native: torch.Tensor
    history: torch.Tensor
    anchor: torch.Tensor
    references: dict
    identity: dict


def slices(p,ids):
    return Packet(p.meta.iloc[ids].reset_index(drop=True),p.obs[ids],p.target[ids],p.native[ids],
                  p.history[ids],p.anchor[ids],{k:v[ids] for k,v in p.references.items()},p.identity)


def cpu(p):
    return Packet(p.meta,p.obs.cpu(),p.target.cpu(),p.native.cpu(),p.history.cpu(),p.anchor.cpu(),
                  {k:v.cpu() for k,v in p.references.items()},p.identity)


def ids_allowed(source,held):
    """Hold out complete operating groups and exact content matches, irrespective of filename."""
    past=frame_hash(source.obs,source.target)
    present=frame_hash(held.obs,held.target)
    block=set.union(*(set(h) for h in present))
    omit=source.meta.group.isin(held.meta.group).to_numpy()
    dup=np.array([not a.isdisjoint(block) for a in past],dtype=bool)
    same=source.meta.file.isin(held.meta.file).to_numpy()
    accepted=np.flatnonzero(~(omit|dup|same))
    assert not any(not past[i].isdisjoint(block) for i in accepted)
    assert not set(source.meta.iloc[accepted].group)&set(held.meta.group)
    assert not set(source.meta.iloc[accepted].file)&set(held.meta.file)
    return accepted,dict(group_windows=int(omit.sum()),identical_frame_windows=int(dup.sum()),file_windows=int(same.sum()))


def unchecked_numeric(role):
    table,raw,digest=archive(role)
    refs={k:v for k,v in raw.items() if k in REFERENCES}
    ids={"registered_archive":digest,"reference_receipt":filestamp(Path(__file__).resolve())}
    return Packet(table,raw["x"],raw["y"],raw["native"],raw["history_endpoint"],raw["midpoint"],refs,ids)


@torch.no_grad()
def numerical_anchors(p,train):
    m=p.meta
    x,b,h,a,y=(q.cuda() for q in (p.obs,p.native,p.history,p.anchor,p.target))
    supervision=y if train else None
    f=fixed_space(x,a,m,"midpoint",native=b,truth=supervision).cpu()
    n=fixed_space(x,h,m,"history_endpoint",truth=supervision).cpu()
    return Packet(m,p.obs,p.target,p.native,n,f,p.references,p.identity)


def current(helper):
    p=dict(development(helper))["strong"]
    data,m,_=numeric_inputs()
    assert m[list(SIZE)].equals(p["meta"][list(SIZE)])
    refs={k:v for k,v in p["references"].items() if k in REFERENCES}
    return cpu(Packet(p["meta"],data["x"],p["truth"],refs["native"],p["references"]["frozen_history_spatial"],
                      p["center"],refs,p["hash"]))


def measured():
    """These panels are already-opened bridge roles. Use the one locked deployment view."""
    receipt=trusted(BRIDGE,"roster.csv.gz")
    cache=BRIDGE_CACHE/receipt["cache"]
    assert filestamp(cache)==receipt["cache_sha256"]
    bank=torch.load(cache,map_location="cpu",weights_only=True)
    roster=pd.read_csv(BRIDGE/"roster.csv.gz",low_memory=False)
    issued=bank["views"]["deployment"]
    m=roster[list(SIZE)+["panel","dt","actual_dt_s"]]
    assert {k for k in m.panel.unique()}=={"source_new","measured_original","measured_expanded"}
    assert np.allclose(m.dt,.02*m.rate.astype(float),atol=1e-7,rtol=0)
    clocked=m.actual_dt_s.notna()
    assert clocked.any()
    assert np.allclose(m.loc[clocked,"actual_dt_s"],m.loc[clocked,"dt"],atol=1e-7,rtol=0)
    for _,block in m.groupby(["panel","file","boundary"]):
        assert len(block)==2 and set(block.rate)=={1,2}
        i,j=block.sort_values("rate").index.tolist()
        torch.testing.assert_close(bank["raw"]["x"][i,:,1::2],bank["raw"]["x"][j,:,-10:],rtol=0,atol=0)
    refs=bank["reference"]
    out={}
    for role,part in m.groupby("panel"):
        i=part.index.to_numpy()
        f={k:v for k,v in refs[role].items() if k in REFERENCES}
        assert all(len(v)==len(i) for v in f.values())
        torch.testing.assert_close(bank["raw"]["native"][i],f["native"],atol=0,rtol=0)
        out[role]=Packet(part.reset_index(drop=True),bank["raw"]["x"][i],bank["y"][i],bank["raw"]["native"][i],
                         issued["h"][i],issued["centre"][i],f,
                         dict(cache=receipt["cache_sha256"],receipt=filestamp(BRIDGE/"receipt.json"),
                              view_weights=receipt["outputs"]["deployment"],measurements=role))
    return out
