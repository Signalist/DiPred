"""Exact support-free evaluation of the independently trained no-update model."""
import torch
from shadow_net import as_tile,pool,up

def without_support(net,x,b,f):
    st=net.operator(x,f)
    dz=net.inner(as_tile(st['ctx'][:,0,:12].float())).tanh()
    eff=2*net.step.tanh()*dz
    hist=net.predict_gate(st,st['prior']+eff)
    delta=(b-f)/st['s'];n,t=len(x),b.size(2)
    feat=st['feat'][:,:,:1]
    cue=torch.cat((pool(delta.asinh()).transpose(1,2),pool(delta.abs().asinh()).transpose(1,2),
                   pool(((hist-f)/st['s']).asinh()).transpose(1,2),torch.zeros_like(feat),feat),2)
    g=net.native(torch.cat((st['ctx'],cue),2).flatten(0,1)).float()
    gate=up(g.reshape(n,t,2,*st['ctx'].shape[-2:]).transpose(1,2))
    return hist+gate.tanh()*(b-f)
