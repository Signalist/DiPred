"""Build observation-only local cues and diagnostic forecast directions."""
from pathlib import Path

import pandas as pd
import torch
from torch.nn import functional as F

from acquire_poitiers import sha_file
from episode_data import Support
from fit_numerical import SHARED
from fit_operator import CENTER, HISTORY
from issue_released import ISSUE, REGISTER, TARGET, verified
from issue_training_windows import previous
from native_components_history import SEEDS
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
SCALE = .10
TILE = (4,8,8)
ARMS = ("clock_motion","power","signed","mismatch")


def tiled(x):
    return F.avg_pool3d(x,TILE)


def spread(p):
    return p.repeat_interleave(TILE[0],dim=2).repeat_interleave(TILE[1],dim=3).repeat_interleave(TILE[2],dim=4)


def moments(a,b):
    return tiled((a*b).mean(dim=1,keepdim=True))


def normalize(d):
    amp = moments(d,d).sqrt()
    unit = torch.where(spread(amp)>1e-6,d/spread(amp.clamp_min(1e-6)),torch.zeros_like(d))
    return amp,unit


@torch.no_grad()
def directions(center, history, native):
    a,h = normalize(history-center)
    b = native-center
    b = b-b.mean(dim=2,keepdim=True)
    v = b-h*spread(moments(h,b))
    c,n = normalize(v)
    overlap = moments(h,n)
    assert float(overlap.abs().max())<.002
    return (h,n),torch.cat((a,c),dim=1)


def rms(x):
    return x.square().mean(dim=1,keepdim=True).sqrt()


def repeat_clock(rates, ref):
    return rates.to(ref).view(-1,1,1,1,1).expand_as(ref)


def fixed_features(x, center, history, native, rate, norm):
    recent = x[:,:,-1:]
    common = torch.where(rate[:,None,None,None,None].eq(1),x[:,:,1::2],x[:,:,-10:])
    dynamics = common.diff(dim=2)
    speed = rms(common).mean(dim=2,keepdim=True)
    flow = rms(dynamics).mean(dim=2,keepdim=True)
    u = (recent-common[:,:,:1]).expand_as(center)
    current = torch.diff(center,dim=2,prepend=recent)
    trail = center-recent
    lead = torch.arange(1,21,device=x.device,dtype=x.dtype).view(1,1,-1,1,1).expand_as(center[:,:1])
    q = torch.cat((speed.expand_as(center[:,:1]),flow.expand_as(center[:,:1]),u,
                   current,trail,history-center,native-center),dim=1)
    return torch.cat(((tiled(q)/SCALE).asinh(), (norm/SCALE).asinh(),
                      tiled(lead/20),tiled(lead*repeat_clock(rate,lead)/20)),dim=1)


def space(x):
    return F.avg_pool3d(x,(1,8,8))


@torch.no_grad()
def short_cues(x, helper):
    moments_by_cut,controls,streams = [],[],[]
    cuts = (8,12,16)
    for cut in cuts:
        past = x[:,:,:cut].contiguous()
        p,alt = helper.forecasts(past)
        e = (x[:,:,cut:cut+4]-p)/SCALE
        adv = torch.diff(p,dim=2,prepend=past[:,:,-1:])/SCALE
        proposal = (alt[:,:,0]-p)/SCALE
        q,v = (d / (d.square().mean((1,2),keepdim=True)+.01).sqrt() for d in (adv,proposal))
        pwr = space(e.square()).mean(dim=2)
        amp = torch.cat((space(q.square().mean(dim=1,keepdim=True)).mean(dim=2),
                         space(v.square().mean(dim=1,keepdim=True)).mean(dim=2)),dim=1)
        controls.append(torch.cat((pwr,amp),dim=1).sqrt().asinh())
        streams.append((e,q,v,space(e).mean(dim=2)))
    for i,(e,q,v,avg) in enumerate(streams):
        swapped = streams[(i-1)%len(streams)][0]
        pair = []
        for z in (e,swapped):
            alignment = space(torch.cat(((z*q).mean(dim=1,keepdim=True),(z*v).mean(dim=1,keepdim=True)),dim=1))
            pair.append(torch.cat((avg,alignment.mean(dim=2)),dim=1).asinh())
        moments_by_cut.append(pair)
    fixed = torch.cat(controls,dim=1)
    signed = torch.cat([x[0] for x in moments_by_cut],dim=1)
    mismatch = torch.cat([x[1] for x in moments_by_cut],dim=1)
    return fixed,signed,mismatch


@torch.no_grad()
def prepare_fields(x, center, history, native, rate, support):
    modes,norm = directions(center,history,native)
    fixed = fixed_features(x,center,history,native,rate,norm)
    extras = tuple(torch.cat(parts) for parts in zip(*(short_cues(z,support) for z in x.split(8))))
    extra = tuple(z.unsqueeze(2).expand(-1,-1,fixed.shape[2],-1,-1) for z in extras)
    return modes,fixed,extra


def cue_pack(fixed, extras, arm):
    p,s,m = extras
    power = torch.zeros_like(p) if arm=="clock_motion" else p
    sign = {"signed":s,"mismatch":m}.get(arm)
    sign = torch.zeros_like(s) if sign is None else sign
    return torch.cat((fixed,power,sign),dim=1)


@torch.no_grad()
def panel(p, helper):
    c = p["refs"][CENTER].cuda()
    h = p["refs"][HISTORY].cuda()
    b = p["refs"]["native"].cuda()
    x,y = p["x"].cuda().contiguous(),p["y"].cuda()
    rate = torch.as_tensor([r["rate"] for r in p["rows"]],device=x.device)
    basis,fixed,extras = prepare_fields(x,c,h,b,rate,helper)
    truth = torch.cat([moments(y-c,d) for d in basis],dim=1)
    active = torch.cat([moments(d,d)>.5 for d in basis],dim=1)
    assert all(v.isfinite().all() for v in (fixed,truth,*extras,*basis))
    return dict(rows=pd.DataFrame(p["rows"]),x=x,y=y,c=c,h=h,b=b,basis=basis,fixed=fixed,extras=extras,
                truth=truth,active=active,refs={k:v for k,v in p["refs"].items()})


def datasets():
    configure()
    old,note = previous(include_targets=True)
    new,proof = verified(ISSUE,"issue")
    label,claim = verified(TARGET,"target")
    assert "y" not in new and proof["target_values_read"]==0 and claim["issue"]==sha_file(ISSUE)
    keys = ("file","boundary","rate")
    assert all(tuple(x[k] for k in keys)==tuple(y[k] for k in keys) for x,y in zip(new["rows"],label["rows"]))
    assert sha_file(REGISTER)==proof["registration"]
    old["refs"] = {k:old["shared"][k] for k in SHARED}
    for name,label_key in ((CENTER,"full"),(HISTORY,"strict_full"),("released_blend","fit_blend")):
        old["refs"][name] = torch.stack([old["predictions"][str(s)][label_key] for s in SEEDS]).mean(0)
    new["refs"][HISTORY] = new["refs"]["history_ensemble"]
    verify = dict(previous=note,issue=sha_file(ISSUE),target=sha_file(TARGET),registration=sha_file(REGISTER))
    helper=Support()
    return panel(old,helper),panel(dict(new,y=label["y"]),helper),verify


def concatenate(old,new,ids,extra):
    a = {k:torch.cat((old[k][ids],new[k][extra])) for k in ("x","y","c","h","b","truth","active","fixed")}
    for k in ("basis","extras"):
        a[k] = tuple(torch.cat((v[ids],w[extra])) for v,w in zip(old[k],new[k]))
    a["rows"] = pd.concat((old["rows"].iloc[ids],new["rows"].iloc[extra]),ignore_index=True)
    return a


def assemble(field, vectors, coefficient):
    return field+sum(d*spread(coefficient[:,i:i+1]) for i,d in enumerate(vectors))
