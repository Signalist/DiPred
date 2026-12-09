"""Offline equal-budget evaluation of spatial rank-six innovation packets."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from calibration_data import held_archive, held_fold
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from phase_basis import oracle, vector
from piv_bridge import SPLITS, common, loaded_bridge
from poitiers_refinement import old_data
from ridge_field_refinement import forecast
from run_phase import OUT as PHASE, SEEDS, locked
from stage_refinement_fields import filestamp, trusted_bank

from innovation_assay import exact_pairs, issue_points, long_rows, measures
from innovation_packets import input_tensors, numeric_inputs, numeric_targets, phase_held
from native_after_history import ASSAY, OUT as COMPLEMENT
from phase_removed_geometry import bands, existing_span, increment, omit, recent
from score_innovation_assay import files, shared_clock
from score_phase_tangents import boot, gain


HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
SIX = ("local_native", "global_envelopes_native", "local_displaced", "local_history")
SCALED = (*SIX, "global_two")


def regional_masks(u):
    h, w = u.shape[-2:]
    y = torch.arange(h, device=u.device)[:, None]
    x = torch.arange(w, device=u.device)[None, :]
    row, col = (y >= h//2), (x >= w//2)
    local = torch.stack((~row & ~col, ~row & col, row & ~col, row & col), dim=-1)
    a, b = ((z+.5)*torch.pi/n for z,n in ((y,h),(x,w)))
    ay, bx = a.cos(), b.cos()
    global_ = torch.stack((torch.ones_like(ay*bx), ay.expand(h,w), bx.expand(h,w), ay*bx), dim=-1)
    return local.flatten(0,1).repeat(2,1), global_.flatten(0,1).repeat(2,1)


def prior_span(blend, phase, native, intermediate, history):
    z = existing_span(blend, phase, native, intermediate)
    history_unit = history.double()/history.shape[2]**.5
    cross = z.transpose(2,3) @ history_unit
    assert cross.abs().max() < 4e-6
    return torch.cat((z, history_unit), dim=-1)


def orthogonal(s, masks, exclude):
    raw = (s.unsqueeze(-1) * masks[None,None,:,None,:]).flatten(-2)
    ray = omit(exclude, raw)
    den = ray.shape[2]
    eigen, mode = torch.linalg.eigh(ray.transpose(2,3) @ ray / den)
    value = eigen[...,-6:]
    valid = value[...,0] > eigen[...,-1].clamp_min(1e-20)*1e-7
    norm = (ray @ mode[...,-6:]) / value.clamp_min(1e-20).sqrt().unsqueeze(2)
    unit = (norm * valid[:,:,None,None]).float().contiguous()
    gram = unit.double().transpose(2,3) @ unit.double() / den
    torch.testing.assert_close(gram,torch.eye(6,device=unit.device,dtype=torch.float64)*valid[:,:,None,None],
                               atol=5e-6,rtol=5e-6)
    cross = exclude.transpose(2,3) @ unit.double() / den**.5
    assert cross.abs().max() < 6e-6
    return unit, valid


def basis_batch(x, n, h, b, phase, intermediate, history, rate):
    exclude = prior_span(b, phase, n, intermediate, history)
    nb = increment(n,x,rate)-increment(h,x,rate)
    last = torch.where(rate[:,None,None,None,None].eq(1),recent(x,2),recent(x,1))
    hist = increment(h,x,rate)-last
    shifted = nb.roll((nb.shape[-2]//4, nb.shape[-1]//2),dims=(-2,-1))
    local, wide = regional_masks(x)
    simple = bands(nb)
    d,mask = {},[]
    for key, values, masks in (
        ("local_native",simple,local),("global_envelopes_native",simple,wide),
        ("local_displaced",bands(shifted),local),("local_history",bands(hist),local),
    ):
        d[key], ok = orthogonal(values,masks,exclude)
        mask.append(ok)
    return d, torch.stack(mask).all(0)


def read_bank(root, scope):
    receipt = json.loads((root/scope/"receipt.json").read_text())
    from dataset_v5 import LOCAL
    path = LOCAL/"fixed_blend_residual"/receipt["bank"]
    assert not receipt["targets_opened"] and filestamp(path) == receipt["bank_sha"]
    return torch.load(path,map_location="cpu",weights_only=True)


def score_case(scope, seed, m, field, historical, closed, y, mask=None):
    rows = []
    for pos in range(0,len(m),5):
        ix = slice(pos,pos+5)
        x,n,h,b,c,inter = [f[ix].cuda() for f in field]
        rate = torch.as_tensor(m.rate.iloc[ix].to_numpy(),device=x.device)
        e = (y[ix]-closed["point"]["frozen"][ix]).cuda()
        cap = closed["budget"][ix].cuda()
        hist = historical["bands"]["history_innovation"][ix].cuda()
        result, valid = basis_batch(x,n,h,b,c,inter,hist,rate)
        good = valid & closed["rank"][ix].cuda()
        result["global_two"] = closed["bands"]["native_orthogonal"][ix].cuda()
        visible = None if mask is None else mask[ix].cuda()
        weights = torch.ones_like(e[:,:1]) if visible is None else visible[:,None].to(e)
        reference = (e.square()*weights).sum((1,3,4))/(2*weights.sum((1,3,4)))
        for arm,z in result.items():
            gain_ = oracle(z,e,cap*good,visible)
            rows.append(long_rows(m.iloc[ix],seed,scope,arm,dict(
                reference=reference.cpu(),oracle_mse=(reference-gain_).cpu(),
                cap=(cap*good).cpu(),active=good.cpu())))
    return pd.concat(rows,ignore_index=True)


def measured_cases():
    from differential_data import Support
    archive=held_archive()
    helper=Support()
    meta,*_=loaded_bridge(0)
    for seed in SEEDS:
        for fold in range(4):
            scope,m,p,y,ref=held_fold(fold,seed,archive)
            ids=np.flatnonzero(meta.panel.eq(scope)&meta.group.isin(SPLITS[fold]))
            w,fac,scalar,_=locked(seed,fold)
            x,n,h=(archive[2][k][ids].cuda() for k in ("x","native","h"))
            torch.testing.assert_close(ref["native"],n.cpu())
            mid, inter=phase_held(p,x,n,forecast(p,w)-p.mean,fac,scalar,PHASE/str(seed)/str(fold))
            rate=torch.as_tensor(m.rate.to_numpy(),device=x.device)
            q=input_tensors(x,n,h,p.mean,mid,inter,rate,helper)
            job=ASSAY/str(seed)/str(fold)
            trusted(job,"fit.pt")
            family=torch.load(job/"fit.pt",map_location="cpu",weights_only=True)
            prior=issue_points(q,[family])
            from native_after_history import complement
            previous=prior["actions"]["history_support"].cuda()
            hpoint=prior["point"]["history_support"]
            closed_q=complement(q,q,hpoint.cuda(),previous)
            restored=dict(budget=closed_q["budget"].cpu(),rank=closed_q["rank"].cpu(),
                          bands={k:v.cpu() for k,v in closed_q["bands"].items()},point={"frozen":hpoint})
            fields=[x.cpu(),n.cpu(),h.cpu(),p.mean.cpu(),mid.cpu(),inter.cpu()]
            point=score_case(scope,seed,m[["file","group","origin","rate","boundary","input_sha256"]],
                             fields,prior,restored,y.cpu())
            source=COMPLEMENT/str(seed)/str(fold)
            verify=trusted(source,"oracle.csv.gz")
            assert verify["reference"]==filestamp(job/"receipt.json")
            yield scope, seed, fold, point, source/"receipt.json"


def historical_cases():
    numeric,m,_=numeric_inputs()
    labels,_=numeric_targets()
    yy=labels["y"]
    exact_pairs(m,numeric["x"],yy,26)
    src,_,pt=old_data(True)
    raw,note=trusted_bank("poitiers_inputs")
    p=common(pd.DataFrame(dict(rate=np.full(len(raw["rows"]),2))),raw["raw"])
    poitiers_registry=pd.DataFrame(src["rows"])[["file","group","origin"]].assign(rate=2,boundary=-1)
    from dataset_v5 import LOCAL
    loc=PHASE/"poitiers"
    rec=json.loads((loc/"receipt.json").read_text())
    path=LOCAL/"fixed_blend_residual"/rec["bank"]
    assert raw["rows"]==src["rows"] and filestamp(path)==rec["bank_sha256"]
    final=torch.load(path,map_location="cpu",weights_only=True)
    for scope,registry,y,mask in (
        ("poitiers",poitiers_registry,pt["y"],pt["mask"]),
        ("numeric",m[["file","group","origin","rate","boundary"]],yy,None),
    ):
        existing=read_bank(ASSAY,scope)
        comp=read_bank(COMPLEMENT,scope)
        for seed in SEEDS:
            key=str(seed)
            if scope=="poitiers":
                b=final[key]["fields"]
                f=note["scale"]
                fields=(p["x"],p["native"]/f,p["h"]/f,b["fixed_half"],b["phase_lead"],b["two_band_scale"])
            else:
                b=numeric["predictions"]
                fields=(numeric["x"],b["native"],b["spatial_history"],b["spatial_midpoint"],
                        b[f"history__{key}"],b[f"frozen_calibrated__{key}"])
            t=score_case(scope,seed,registry,fields,existing[key],comp[key],y,mask)
            yield scope, seed, "archived", t, COMPLEMENT/scope/"score"/"receipt.json"


def compare(scopes):
    rows = []
    for scope, p in scopes:
        plans=[("full",p),*((f"rate{rate}",j) for rate,j in p.groupby("rate"))]
        if scope!="poitiers":
            plans.extend((f"matched{rate}",j) for rate,j in shared_clock(p).groupby("rate"))
        for clock, split in plans:
            f=files(split,["arm"],("reference","oracle_mse","active","cap"))
            w=f.oracle_mse.unstack("arm")
            w["frozen"]=f.xs("global_two",level="arm").reference
            pairs=[*((name,"frozen") for name in SCALED),*(("local_native",name) for name in SCALED[1:])]
            for a,b in pairs:
                rows.append(dict(scope=scope,clock=clock,arm=a,reference=b,
                                 coverage=f["active"].mean(),cap=f.cap.mean(),**boot(w[[a,b]],gain)))
    return pd.DataFrame(rows)


@torch.inference_mode()
def run():
    setup()
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(4)
    cases=[]
    for generator in (measured_cases, historical_cases):
        for scope,seed,fold,p,source in generator():
            root=OUT/scope/str(seed)/str(fold)
            root.mkdir(exist_ok=True,parents=True)
            assert p.groupby(["file","origin","rate","arm"]).lead.nunique().eq(20).all()
            p.to_csv(root/"leads.csv.gz",index=False,compression=GZIP)
            save(root,scope=scope,seed=seed,fold=fold,baseline=filestamp(source),
                 new_native_denoises=0,new_confirmation_opened=0)
            cases.append(p)
            print(scope,seed,fold,"geometry scored",flush=True)
    full=pd.concat(cases,ignore_index=True)
    q=compare(full.groupby("scope"))
    q.to_csv(OUT/"paired.csv",index=False)
    save(OUT,code=filestamp(__file__),protocol=filestamp(HERE/"PROTOCOL.md"),
         new_native_denoises=0,new_confirmation_opened=0)
    print(q[q.clock.eq("full")].round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
