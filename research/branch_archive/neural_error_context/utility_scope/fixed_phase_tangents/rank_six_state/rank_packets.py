"""Physical 20-lead targets and stable canonical features for the frozen-forecast assay."""

import numpy as np
import pandas as pd
import torch

from calibration_data import held_fold, source_fold
from fit_mixed_piv import base_meta
from fit_phase import trusted
from local_ceiling import prior_span, read_bank, regional_masks
from phase_basis import rms
from piv_bridge import SPLITS, loaded_bridge
from ridge_field_refinement import forecast
from run_phase import OUT as PHASE, locked

from innovation_assay import issue_points
from innovation_packets import input_tensors, phase_held, phase_source
from native_after_history import ASSAY, source_targets
from phase_removed_geometry import bands, coefficient_terms, increment, omit, recent
from train_phase_state import source_data


def canonical(signal, masks, exclude):
    base = bands(signal)
    ray = omit(exclude, (base.unsqueeze(-1)*masks[None,None,:,None,:]).flatten(-2))
    size = ray.shape[2]
    value, axes = torch.linalg.eigh(ray.transpose(2,3) @ ray / size)
    retained = value[...,-6:]
    keep = retained[...,0] > value[...,-1].clamp_min(1e-20)*1e-7
    axes = axes[...,-6:]
    inversion = (axes * retained.clamp_min(1e-20).rsqrt().unsqueeze(-2)) @ axes.transpose(2,3)
    z = (ray @ inversion) * keep[:,:,None,None]
    p = (axes @ axes.transpose(2,3)) * keep[:,:,None,None]
    geom = z.transpose(2,3) @ z / size
    torch.testing.assert_close(geom,p,atol=5e-7,rtol=8e-6)
    assert (exclude.transpose(2,3) @ z / size**.5).abs().max()<6e-6
    gap = (retained[...,0]-value[...,-7])/retained[...,0].clamp_min(1e-20)
    return z.float().contiguous(),p.float().contiguous(),keep,gap.float()


def support(x, helper, rate):
    terms = []
    for cut in (12,16):
        ex = x[:,:,:cut].contiguous()
        v,_ = helper.forecasts(ex)
        observed = x[:,:,cut:cut+4]
        e = observed-v
        fast = e[:,:,2:]-e[:,:,:2]
        slow = e[:,:,2:]-e[:,:,1:3]
        motion = torch.where(rate[:,None,None,None,None].eq(1),fast,slow).mean(2,keepdim=True)
        terms.append(0.5*(e.mean(2,keepdim=True)+motion))
    torch.backends.cuda.matmul.allow_tf32 = False
    return terms


def to_tokens(x):
    return x.unflatten(-1,(2,4)).transpose(-1,-2)


def design(field_set, prior_band, old_action, center, old_cap, old_rank, rate, helper):
    x,n,h,blend,phase,intermediate = field_set
    torch.backends.cuda.matmul.allow_tf32 = False
    before = rms(old_action)
    cap = (old_cap.square()-before.square()).clamp_min(0).sqrt()
    scale = x.square().mean((1,2,3,4)).sqrt().clamp_min(1e-4)
    lead = x.new_tensor(range(1,21))[None].expand(len(x),-1)/20
    dt = rate[:,None].expand_as(lead)/2

    observed = support(x,helper,rate)
    exclude = prior_span(blend,phase,n,intermediate,prior_band)
    _,global_envelope = regional_masks(x)
    native = increment(n,x,rate)-increment(h,x,rate)
    baseline_change = increment(center,x,rate)
    last = torch.where(rate[:,None,None,None,None].eq(1),recent(x,2),recent(x,1))
    history = increment(h,x,rate)-last
    # Both arms use the same newly available common cap.
    nb,np_,nv,ng = canonical(native,global_envelope,exclude)
    hb,hp,hv,hg = canonical(history,global_envelope,exclude)
    cap = cap*(old_rank & nv & hv)
    features = {}
    for label,basis,projector,gap,field_ in (
        ("native",nb,np_,ng,native),("history",hb,hp,hg,history),
    ):
        def project(z):
            return (32 * to_tokens(coefficient_terms(basis,z.expand_as(center)))/scale[:,None,None,None]).asinh()
        scalars = torch.stack((lead,dt,(32*cap/scale[:,None]).asinh()),dim=-1)
        constant = scalars[:,:,None].expand(-1,-1,4,-1)
        query = torch.cat([project(q) for q in (field_,history,baseline_change)] + [constant], dim=-1)
        signed = torch.cat([project(a) for a in observed],dim=-1)
        shifted = torch.cat([project(a.roll((x.shape[-2]//4,x.shape[-1]//2),dims=(-2,-1))) for a in observed],dim=-1)
        assert query.shape[-1]==9 and signed.shape[-1]==4
        features[label] = dict(basis=basis,projector=projector,query=query,signed=signed,
                               shifted=shifted,empty=torch.zeros_like(signed),gap=gap)
    assert not any(t.requires_grad for t in (x,n,h,center))
    return dict(center=center,physical_cap=cap,old_cap=old_cap,old_action=old_action,
                scale=scale[:,None],features=features,cap=cap/scale[:,None])


def supervised(pack, truth):
    error = truth - pack["center"]
    pack["risk0"] = rms(error).square()
    for item in pack["features"].values():
        item["target"] = coefficient_terms(item["basis"],error)/pack["scale"][:,:,None]
    return pack


@torch.no_grad()
def training(seed, fold, bank, helper):
    _,factor,scalar,_ = locked(seed,fold)
    rows,y,pre = source_data(seed,fold,bank,factor,scalar,helper)
    m,p,y_check,idx = source_fold(fold,seed)
    assert m.equals(rows)
    torch.testing.assert_close(y,y_check,rtol=0,atol=0)
    x,n,h = (bank["raw"][key][idx].cuda() for key in ("x","native","h"))
    phase = phase_source(rows,pre)
    rate = torch.as_tensor(m.rate.to_numpy(),device=x.device)
    q = input_tensors(x,n,h,p.mean,phase,pre["base"],rate,helper)
    center,step = source_targets(q,rows,y)
    out=design((x,n,h,p.mean,phase,pre["base"]),q["bands"]["history_innovation"],step,
               center,q["budget"],q["rank"],rate,helper)
    return rows,y,supervised(out,y)


@torch.no_grad()
def measured(seed,fold,cache,helper):
    scope,m,p,y,ref = held_fold(fold,seed,cache)
    meta,*_ = loaded_bridge(fold)
    idx = np.flatnonzero(meta.panel.eq(scope)&meta.group.isin(SPLITS[fold]))
    assert base_meta(meta.iloc[idx]).input_sha256.tolist() == m.input_sha256.tolist()
    w,fac,scalar,details = locked(seed,fold)
    x,n,h = (cache[2][k][idx].cuda() for k in ("x","native","h"))
    torch.testing.assert_close(ref["native"],n.cpu(),atol=0,rtol=0)
    phase,intermediate = phase_held(p,x,n,forecast(p,w)-p.mean,fac,scalar,PHASE/str(seed)/str(fold))
    rate = torch.as_tensor(m.rate.to_numpy(),device=x.device)
    q = input_tensors(x,n,h,p.mean,phase,intermediate,rate,helper)
    job = ASSAY/str(seed)/str(fold)
    trusted(job,"fit.pt")
    head = torch.load(job/"fit.pt",map_location="cpu",weights_only=True)
    a = issue_points(q,[head])
    pack = design((x,n,h,p.mean,phase,intermediate),q["bands"]["history_innovation"],a["actions"]["history_support"].cuda(),
                  a["point"]["history_support"].cuda(),q["budget"],q["rank"],rate,helper)
    return scope,m,y,pack,details


@torch.no_grad()
def pack_from_seal(scope,seed,fields,registry,helper,archived=None):
    if archived is None:
        archived = read_bank(ASSAY,scope)
    a = archived[str(seed)]
    moved = [z.to("cuda") for z in fields]
    rate = torch.as_tensor(registry.rate.to_numpy(),device="cuda")
    return design(moved,a["bands"]["history_innovation"].cuda(),a["actions"]["history_support"].cuda(),
                  a["point"]["history_support"].cuda(),a["budget"].cuda(),a["rank"].cuda(),rate,helper)
