"""Open registered real-velocity caches without issuing a new backbone trajectory."""

from issue_panel import RESULT as ACTIVITY, load_panel

from dataclasses import dataclass
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from cadence_data import CACHE, REFS
from dense_hindcast import sample_scale, support_error
from direction_data import CAD, by_ref, subsets
from episode_data import Support
from history_basis import XOnlyCenter, source_identity
from kinematics_data import digest, physical
from local_data import derive
from score_directions import IDS

ROOT = Path(__file__).resolve().parent
DOMAINS = ("rayleigh_benard","source")
ROLES = ("fit","train","source_selection","valid")
FIT = ("fit","train")
REFERENCES = ("native","strict_history","simple_refit","strong_direct","prior_final",
              "ordinary_logit","ordinary_ridge","fforma6","empirical","past_mean","persistence")
CANDIDATES = ("strict_history","simple_refit","strong_direct","prior_final",
              "ordinary_logit","ordinary_ridge","fforma6","empirical")
ARMS = ("aligned","shifted_phase","history_phase","matched_motion")
PHYSICAL = ("x","y","error",*REFERENCES)
FOLD_GROUP = ["domain","file","member"]


def registered(role):
    manifest = CAD/f"{role}_identity.json"
    details = json.loads(manifest.read_text())
    path = CACHE/details["cache"]
    assert path.is_file() and digest(path)==details["sha"]
    book = torch.load(path,map_location="cpu",weights_only=False)
    assert len(book["x"])==details["windows"] and details["refs"]==list(REFS)
    return book,dict(cache=details["sha"],manifest=digest(manifest),role=role)


def mark(rows,data,phase,panel):
    n = len(rows)
    assert all(len(v)==n for v in data.values())
    assert not rows.duplicated(IDS).any()
    x,y = (data[k].cpu().numpy() for k in ("x","y"))
    output = rows.assign(phase=phase,panel=panel,stratum="canonical" if panel=="canonical" else rows.stratum,
                         input_sha256=[hashlib.sha256(a.tobytes()).hexdigest() for a in x],
                         target_sha256=[hashlib.sha256(b.tobytes()).hexdigest() for b in y])
    return output.reset_index(drop=True)


def canonical(role,history,support):
    pack,stamp = registered(role)
    eligible = subsets(pack,role)
    ids = np.asarray([k for k in eligible if pack["meta"][k]["domain"] in DOMAINS],dtype=np.int64)
    # Reuse the original observed-only auxiliary and history transforms. derive may cache its own metadata.
    auxiliary = derive(role,pack,eligible,history,support)
    within = np.flatnonzero(np.isin(eligible,ids))
    assert np.array_equal(eligible[within],ids)
    refs = by_ref(pack["refs"][ids])
    values = {k:refs[k].float() for k in REFERENCES if k!="strict_history"}
    values.update(x=pack["x"][ids].float(),y=pack["y"][ids].float(),
                  error=auxiliary["observed_error"][within].float(),strict_history=auxiliary["h"][within].float())
    meta = pd.DataFrame([pack["meta"][k] for k in ids])
    phase = "fit" if role in FIT else "development"
    stamp["derived"] = auxiliary["receipt"]
    stamp["legal_history"] = source_identity(role)
    return mark(meta,values,phase,"canonical"),values,stamp


@torch.inference_mode()
def activity(support):
    meta,pack,receipt = load_panel()
    assert set(meta.domain)==set(DOMAINS)
    assert receipt["forecasts_computed_before_target_reads"] and receipt["denoises_per_window"]==4
    p = dict(pack)
    p["strict_history"] = p["strong_state_history"]
    p["error"] = torch.cat([support_error(x,support) for x in p["x"].split(16)])
    vals = {k:p[k].float().cpu() for k in PHYSICAL}
    rows = mark(meta,vals,meta.phase,"activity")
    stamp = dict(cache=receipt["cache_sha"],manifest=digest(ACTIVITY/"issue.json"),
                 registration=receipt["identity"]["origins"])
    return rows,vals,stamp


def original(rows):
    return set(map(tuple,rows[FOLD_GROUP].astype({"member":int}).to_numpy()))


def combine(items):
    cols = set(items[0][1])
    assert cols==set(PHYSICAL) and all(set(v)==cols for _,v,_ in items)
    rows = pd.concat([m for m,_,_ in items],ignore_index=True)
    fields = {k:torch.cat([v[k] for _,v,_ in items]) for k in PHYSICAL}
    assert all(torch.isfinite(v).all() for v in fields.values())
    f = rows.phase.eq("fit")
    fids,dids = original(rows[f]),original(rows[~f])
    assert fids.isdisjoint(dids),sorted(fids&dids)
    assert set(rows[f].input_sha256).isdisjoint(rows[~f].input_sha256)
    assert set(rows[f].target_sha256).isdisjoint(rows[~f].target_sha256)
    repeated = f & rows.duplicated("input_sha256")
    keep = np.flatnonzero(~repeated)
    dedup = rows.loc[repeated,["panel",*IDS,"input_sha256","target_sha256"]]
    table = rows.iloc[keep].reset_index(drop=True)
    return table,{k:v[keep] for k,v in fields.items()},dedup


@torch.inference_mode()
def load():
    history,support = XOnlyCenter(),Support()
    items = [canonical(r,history,support) for r in ROLES]
    items.append(activity(support))
    rows,fields,dedup = combine(items)
    return rows,fields,dedup,{i[2].get("role","activity"):i[2] for i in items}


def fold_weights(rows,values):
    group = rows[["domain","file"]].assign(mse=values)
    return group.groupby(["domain","file"]).mse.mean().groupby(level=0).mean()


@torch.no_grad()
def select_anchor(rows,fields):
    src = np.flatnonzero(rows.phase.eq("fit"))
    a = rows.iloc[src].reset_index(drop=True)
    y = fields["y"][src]
    metrics = {}
    records = []
    for k in CANDIDATES:
        loss = (fields[k][src]-y).square().mean((1,2,3,4)).numpy()
        metrics[k] = fold_weights(a,loss)
    for k in CANDIDATES:
        risk = metrics[k]
        ratio = risk/metrics["strict_history"]
        records.append(dict(candidate=k,ratio=ratio.mean(),**{d:risk[d] for d in DOMAINS}))
    table = pd.DataFrame(records).sort_values(["ratio","candidate"],ignore_index=True)
    return table.iloc[0].candidate,table,metrics


def order(rows,steps,seed):
    train = rows[rows.phase.eq("fit")]
    samples = {d:{name:part.index.to_numpy() for name,part in g.groupby("file")} for d,g in train.groupby("domain")}
    rng = np.random.default_rng(seed+31856)
    return np.stack([np.asarray([rng.choice(samples[d][f]) for d in DOMAINS
                       for f in rng.choice(sorted(samples[d]),4,replace=False)]) for _ in range(steps)])


def pool(v):
    return F.avg_pool3d(v,(1,4,4))


def level(v):
    return v.mean(2,keepdim=True)


def match(v,ref,axes):
    amp = ref.square().sum(axes,keepdim=True).sqrt()
    use = v.square().sum(axes,keepdim=True).sqrt()
    result = torch.where(use>1e-10,v*(amp/use.clamp_min(1e-10)),ref)
    torch.testing.assert_close(result.square().sum(axes,keepdim=True),amp.square(),rtol=4e-6,atol=2e-8)
    return result


@dataclass
class Inputs:
    shared: torch.Tensor
    phase: dict
    support: dict
    scale: torch.Tensor
    anchor: torch.Tensor


@torch.no_grad()
def descriptors(x,base,native,history,observed_error,rate):
    scale = sample_scale(x)
    x,b,n,h,e = (pool(v) for v in (x,base,native,history,observed_error))
    x_last = x[:,:,-1:].expand_as(h)
    movement = x[:,:,-5:].diff(dim=2)
    p = n-level(n)
    h_phase = h-level(h)
    shifted = p.roll(7,dims=2)
    torch.testing.assert_close(level(shifted),level(p),atol=3e-7,rtol=0)
    clock = x.new_tensor(rate)[:,None,None,None,None]
    time = torch.arange(1,21,device=x.device,dtype=x.dtype)[None,None,:,None,None]
    envelope = p.square().sum(1,keepdim=True).sqrt()
    whole_energy = (p.square().mean((1,2),keepdim=True)+1e-20).sqrt()
    common = (x_last, h-x_last, b-x_last, level(n).expand_as(n)-x_last,
              movement.mean(2,keepdim=True).expand_as(b),
              b-torch.cat((b[:,:,:1],b[:,:,:-1]),dim=2),envelope,whole_energy.expand_as(envelope))
    seq = torch.cat((*[(v/scale).asinh() for v in common],
                     (time*clock/40).expand_as(envelope),(clock/2).expand_as(envelope)),dim=1)
    controls = (p,shifted,match(h_phase,p,(1,2)),p)
    phases = {name:(v/scale).asinh() for name,v in zip(ARMS,controls)}
    observed_motion = match(movement,e,(1,))
    support = {arm:(observed_motion if arm=="matched_motion" else e).div(scale).asinh() for arm in ARMS}
    # The observed velocity is shared, with individual history positions kept.
    share_observed = (x[:,:,-8:]/scale).asinh().flatten(1,2)[:,:,None].expand(-1,-1,20,-1,-1)
    return Inputs(torch.cat((seq,share_observed),dim=1),phases,support,scale,base)
