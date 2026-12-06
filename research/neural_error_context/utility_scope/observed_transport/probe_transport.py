"""Check compatibility of issued velocities with an observed transport relation."""

import json
from pathlib import Path

import torch

from kinematics_data import device, digest
from local_data import load_pool, sample_scale
from rank_utility import actual, compare, ridge, simple_features
from readout_data import FIT, VALID


HERE = Path(__file__).resolve().parent


def kinematic(uv):
    u,v = uv[:,0],uv[:,1]
    w = .5*(v[...,1:-1,2:]-v[...,1:-1,:-2]-u[...,2:,1:-1]+u[...,:-2,1:-1])
    inside = w[...,1:-1,1:-1]
    dx = .5*(w[...,1:-1,2:]-w[...,1:-1,:-2])
    dy = .5*(w[...,2:,1:-1]-w[...,:-2,1:-1])
    advection = -(u[...,2:-2,2:-2]*dx+v[...,2:-2,2:-2]*dy)
    laplace = w[...,1:-1,2:]+w[...,1:-1,:-2]+w[...,2:,1:-1]+w[...,:-2,1:-1]-4*inside
    delta = inside[:,1:]-inside[:,:-1]
    a = .5*(advection[:,1:]+advection[:,:-1])
    b = .5*(laplace[:,1:]+laplace[:,:-1])
    return delta,torch.stack((a,b),-1)


def tiles(value):
    n,t = value.shape[:2]
    return value.reshape(n,t,4,7,4,15,-1).permute(0,2,4,1,3,5,6).flatten(3,5)


def solve(value, regressors):
    y = tiles(value.unsqueeze(-1)).double()
    a = tiles(regressors).double()
    energy = a.square().mean(-2,keepdim=True).sqrt().clamp_min(1e-12)
    n = a/energy
    moment = (n.transpose(-1,-2)@n)/n.shape[-2]
    vector = (n.transpose(-1,-2)@y)/n.shape[-2]
    ridge = .05*torch.eye(2,device=a.device,dtype=a.dtype)
    return (torch.linalg.solve(moment+ridge,vector)/energy.squeeze(-2).unsqueeze(-1)).float()


def predict(features,beta):
    return (tiles(features)@beta).squeeze(-1)


def compress(m):
    return torch.stack((m.mean((1,2)),m.std((1,2),unbiased=False)),1)


def comparable(before,paths,scale,shifted=False):
    x1,x2 = kinematic(before[:,:,:16])
    def aligned(f):
        return f.roll((7,15),dims=(2,3)) if shifted else f
    beta = solve(x1,aligned(x2))
    normal = tiles(x1.unsqueeze(-1)).square().mean((1,2,3,4)).sqrt().clamp_min(scale*.0001)
    fields = []
    for seq in (before[:,:,-5:],*paths):
        delta,p = kinematic(seq)
        value = tiles(delta.unsqueeze(-1)).squeeze(-1)
        estimated = predict(aligned(p),beta)
        unit = normal[:,None,None]
        defect = ((value-estimated)/unit.unsqueeze(-1)).square().mean(-1).log1p()
        denom = (value.square()+estimated.square()).sum(-1).clamp_min(1e-16)
        orientation = (2*(value*estimated).sum(-1)/denom)
        fields.extend((compress(defect),compress(orientation)))
    return torch.cat(fields,1)


def magnitudes(before,paths,scale):
    y,p = kinematic(before[:,:,:16])
    base = torch.cat((y.unsqueeze(-1),p),-1).square().mean((1,2,3)).sqrt().clamp_min(scale*.0001)
    features = []
    for seq in (before[:,:,-5:],*paths):
        dy,z = kinematic(seq)
        v = tiles(torch.cat((dy.unsqueeze(-1),z),-1)).square().mean(-2).sqrt()
        q = (v/base[:,None,None,:]).log1p()
        features.extend([compress(q[...,j]) for j in range(q.shape[-1])])
    return torch.cat(features,1)


@torch.inference_mode()
def features(pool,scale):
    _, prior = simple_features(pool,scale)
    variants = {k:[] for k in ("term_magnitude","transport_aligned","transport_shifted")}
    for first in range(0,len(prior),12):
        block = slice(first,first+12)
        x = pool["x"][block]
        paths = [torch.cat((x[:,:,-1:],pool[k][block]),2) for k in ("h","combo","native")]
        basic = torch.cat((prior[block],magnitudes(x,paths,scale)),1)
        variants["term_magnitude"].append(torch.cat((basic,basic.new_zeros(len(basic),16)),1))
        for name,shifted in (("transport_aligned",False),("transport_shifted",True)):
            variants[name].append(torch.cat((basic,comparable(x,paths,scale,shifted)),1))
    return {key:torch.cat(value) for key,value in variants.items()}


def main():
    device()
    source,s,si = load_pool(FIT)
    dev,d,di = load_pool(VALID)
    assert set(zip(s.domain,s.file)).isdisjoint(zip(d.domain,d.file))
    scale = float(sample_scale(source["x"]).median())
    true,_ = actual(source,scale)
    ft,fv = features(source,scale),features(dev,scale)
    probs, weights = {},{}
    for name,t in ft.items():
        assert torch.isfinite(t).all() and torch.isfinite(fv[name]).all()
        probs[name],weights[name] = ridge(s,t,true,fv[name])
    compare(source,s,dev,d,probs,scale,HERE)
    (HERE/"receipt.json").write_text(json.dumps(dict(
        code=digest(Path(__file__)),fit=si,development=di,fit_windows=len(s),held_windows=len(d),
        fit_features_with_observed_prefix_only=True,no_geometry_identifier=True,new_denoises=0,
        ridge_weights=weights,independent_confirmation_opened=0,
    ),indent=2)+"\n")
    print("Finished the legal transport-defect test on",len(d),"real held windows.")


if __name__=="__main__":
    main()
