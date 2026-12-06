"""Physical step directions with the shared forecast span removed."""

import json
from pathlib import Path

import torch

from band_basis import BANDS, bands, dot, join, norm, tile, untile
from projected_phase import CUTS
from visible_contrast import HERE as FINE, embed, features

HERE=Path(__file__).resolve().parent
BASE="simple_refit"
ARMS=("stage_aligned","stage_space_wrong","stage_time_wrong","stage_support_wrong","physical_steps")
RIDGE=.04


def group(x):
    n,t,h,w,d=x.shape
    assert t==20
    return x.reshape(n,4,5,h,w,d).permute(0,1,3,4,2,5).flatten(-2)


def ungroup(x,template):
    d=template.shape[-1]
    a=x.unflatten(-1,(5,d)).permute(0,1,4,2,3,5).flatten(1,2)
    return a


def normalized(x):
    return x/norm(x).clamp_min(1e-14)


def q_basis(fields):
    orth=[]
    for field in fields:
        u=field.double()
        residual=u.clone()
        for q in orth:
            residual=residual-dot(residual,q)*q
        residual_power=norm(residual)
        significant=residual_power > (norm(u)*1e-7+1e-12)
        orth.append(torch.where(significant,normalized(residual),torch.zeros_like(residual)))
    return orth


def project(vector,directions):
    u=vector.double()
    for q in directions:
        u=u-dot(u,q)*q
    return u


def step(field,x,interval):
    return field-torch.cat((x[:,:,-interval:],field[:,:,:-interval]),dim=2)


def visibility_weight(device):
    receipt=json.loads((FINE/"visibility"/"receipt.json").read_text())
    return torch.as_tensor(receipt["weights"]["native_query_contrast"],device=device)


def prepare(bank,visible_weight):
    x,b,p,o,h=(bank[v] for v in ("x","native",BASE,"ordinary_logit","strong_state_history"))
    center=.5*(p+o)
    visible=(features(bank,"native_query")@visible_weight).permute(0,4,1,2,3)
    span=(o-p,b-center,h-center,step(center,x,1),embed(visible,p))
    d1=bank["stage33"]-bank["stage66"]
    d2=bank["stage0"]-bank["stage33"]
    actual=(d1,d2)
    candidates={"stage_aligned":actual,"stage_support_wrong":actual,
                "stage_space_wrong":tuple(d.roll((8,16),dims=(-2,-1)) for d in actual),
                "stage_time_wrong":tuple(d.roll(5,dims=2) for d in actual),
                "physical_steps":(step(b,x,1),step(b,x,4))}
    short=bank["support"][:,:,-4:]
    assert short.size(2)==4 and CUTS[-1]==16
    evidence=short[:,:,[0,1,2,3,3]].repeat(1,1,4,1,1)
    altered=short.roll(2,dims=2)[:,:,[0,1,2,3,3]].repeat(1,1,4,1,1)
    return (tuple(bands(v) for v in span), {k:tuple(bands(v) for v in pair) for k,pair in candidates.items()},
            bands(evidence),bands(altered),bands(center),bands(b-center))


def band_design(prepared,i):
    common,prototypes,evidence,moved,center,hint=prepared
    span=q_basis([group(tile(p[i])) for p in common])
    template=tile(center[i])
    raw={arm:[group(tile(v[i])) for v in u] for arm,u in prototypes.items()}
    d={arm:[project(v,span) for v in row] for arm,row in raw.items()}
    radius=norm(group(tile(hint[i]))).double()
    # If any arm has no vector in a slot, all arms receive zero energy there.
    active=torch.stack([torch.stack([norm(v)>1e-9 for v in pair]) for pair in d.values()]).all(0)
    s=(normalized(group(tile(evidence[i])).double()),normalized(group(tile(moved[i])).double()))
    out={}
    errors=[]
    for name,row in d.items():
        vectors=[normalized(z)*radius*active[k] for k,z in enumerate(row)]
        known=s[1] if name=="stage_support_wrong" else s[0]
        gates=[dot(normalized(z),known) for z in row]
        regressors=[*vectors,*(v*g for v,g in zip(vectors,gates))]
        out[name]=torch.stack(regressors,dim=-1).float()
        for v in vectors:
            errors.extend(float((dot(v,q).abs()/norm(v).clamp_min(1e-12)).max()) for q in span)
    assert max(errors)<2e-6
    return out,template,max(errors)


def normal(x,y):
    left=x.permute(1,0,2,3,4,5).reshape(4,-1,x.shape[-1]).double()
    right=y.permute(1,0,2,3,4).reshape(4,-1,1).double()
    gram=left.transpose(1,2)@left
    cross=left.transpose(1,2)@right
    return gram,cross.squeeze(-1)


def solve(gram,cross):
    regularizer=torch.diag_embed(RIDGE*gram.diagonal(dim1=-2,dim2=-1).clamp_min(1e-14))
    return torch.linalg.solve(gram+regularizer,cross.unsqueeze(-1)).squeeze(-1).float()


def pressure(bank,weights,visible):
    prepared=prepare(bank,visible)
    increments={arm:[] for arm in ARMS}
    tests=[]
    for i,_ in enumerate(BANDS):
        x,template,gap=band_design(prepared,i)
        tests.append(gap)
        for arm,v in x.items():
            d=(v*weights[arm][i][None,:,None,None,None,:]).sum(-1)
            increments[arm].append(untile(ungroup(d,template),prepared[4][i]))
    return {arm:join(z) for arm,z in increments.items()},max(tests)
