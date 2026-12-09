"""Form causal 0.04 s backtests from identical physical observation taps."""

import numpy as np
import torch

from spatial_model import haar


CUTS=(5,6)
GRID=(0.04,0.08,0.12,0.16)
ARMS=("signed","shifted","observed")


def common_history(x,rate):
    assert x.ndim==5 and x.shape[1]==2 and x.shape[2]==20 and len(x)==len(rate)
    assert set(rate.tolist())<={1,2}
    return torch.where(rate.eq(1)[:,None,None,None,None],x[:,:,1::2],x[:,:,-10:])


def moments(a):
    return torch.cat((a.mean(2,keepdim=True),a[:,:,-1:]-a[:,:,:1]),dim=1)


@torch.no_grad()
def prepare(x,rate,helper):
    observed=common_history(x,rate)
    signed,physical=[],[]
    for cut in CUTS:
        prefix=observed[:,:,:cut].contiguous()
        actual=observed[:,:,cut:cut+len(GRID)]
        forecasts=helper.ff(prefix)[:,:,:len(GRID)]
        assert actual.shape==forecasts.shape and forecasts.shape[2]==4
        signed.append(moments(actual-forecasts))
        physical.append(moments(actual-observed.mean(2,keepdim=True)))
    return torch.cat(signed,dim=1),torch.cat(physical,dim=1)


@torch.no_grad()
def causality(x,rate,helper):
    ten=common_history(x,rate).contiguous()
    for cut in CUTS:
        prior=ten[:,:,:cut].contiguous()
        old=helper.ff(prior)[:,:,:len(GRID)].clone()
        new=ten.clone()
        new[:,:,cut:]=new[:,:,cut:] + .217
        rep=helper.ff(new[:,:,:cut].contiguous())[:,:,:len(GRID)]
        torch.testing.assert_close(old,rep,atol=0,rtol=0)


def rms(q):
    return q.square().mean((0,2,3,4),keepdim=True).sqrt().clamp_min(1e-8)


def contexts(train,held,training_data,held_data):
    s,a=train
    p,b=held
    # Equal units for the observed-only control estimated on admitted training observations.
    rescale=rms(s/training_data["scale"])/rms(a/training_data["scale"])
    train_=(s,a*rescale)
    held_=(p,b*rescale)
    features={}
    for label,packet,vals in (("train",training_data,train_),("held",held_data,held_)):
        raw,obs=vals
        off=(raw.shape[-2]//4,raw.shape[-1]//2)
        wrong=raw.roll(off,dims=(-2,-1))
        torch.testing.assert_close(raw.square().sum((1,3,4)),wrong.square().sum((1,3,4)),rtol=4e-6,atol=1e-8)
        features[label]={name:haar(q/packet["scale"]) for name,q in zip(ARMS,(raw,wrong,obs))}
    return features,rescale


def fill(packet,context):
    base=packet["query"].clone()
    assert torch.count_nonzero(base[:,48:80])==0 and context.shape[1]==32
    base[:,48:80]=context.expand(-1,-1,20,-1,-1)
    return {**packet,"query":base}


def pairs(x,rate,rows,support):
    seen=[]
    observed=common_history(x,rate)
    for (file,boundary),block in rows.groupby(["file","boundary"]):
        g=block.sort_values("rate")
        if len(g)!=2:
            continue
        assert g.rate.tolist()==[1,2]
        a,b=g.index.tolist()
        assert torch.equal(observed[a],observed[b])
        torch.testing.assert_close(support[a],support[b],rtol=4e-6,atol=3e-8)
        seen.append((file,int(a),int(b),float((support[a]-support[b]).abs().max())))
    return seen
