"""Check the frozen forecasts and backpropagation across actual window boundaries on training prefixes."""
import json
import torch
from flow import records,fields
from complement import data
from .data import ROOT
from .lag_filter import FieldPath,Filter,derivative_enabled,run_block
from wake_audit.evaluate import configure


def probe(domain):
    torch.manual_seed(97)
    if domain=='dipred':
        row=records('train')[0]
        a=fields([dict(row,start=0)],0,60)
        exclude=[row['group']]
    else:
        import numpy as np
        row=data.records('forced_fit')[0]
        a=torch.tensor(np.load(data.storage(row),mmap_mode='r')[:,:60].copy(),device='cuda')[None]
        exclude=[row['file']]
    x=a[:,:,:20].contiguous()
    f=FieldPath(domain)
    head=Filter('signed').cuda()
    with torch.no_grad():
        rr=f.system.reference(x,40,exclude)
        ref=f.system.base(x)
    h=x.clone().requires_grad_()
    b=derivative_enabled(f.system,h)
    maxdiff=float((b-ref).abs().max())
    v=run_block(f,head,x,x,rr[:,:,:20],0)
    v.retain_grad()
    next_v=run_block(f,head,x,v,rr[:,:,20:40],20)
    loss=(next_v-a[:,:,40:60]).square().mean()
    g,bw=torch.autograd.grad(loss,(v,head.net[-1].weight),retain_graph=True)
    frozen=f.system.base.net if domain=='dipred' else f.system.base
    assert all(not p.requires_grad and p.grad is None for p in frozen.parameters())
    # Finite differences in a normalized steepest-descent direction on exactly this same early field.
    direction=(g/g.square().mean().clamp_min(1.e-30).sqrt()).detach()
    eps=.0003*x.square().mean().sqrt()
    with torch.no_grad():
        def loss_at(offset):
            vv=run_block(f,head,x,v+offset*direction,rr[:,:,20:40],20)
            return (vv.double()-a[:,:,40:60].double()).square().mean()
        fd=(loss_at(eps)-loss_at(-eps))/(2*eps)
    analytic=(g.double()*direction.double()).sum()
    rel=float((fd-analytic).abs()/analytic.abs())
    assert maxdiff==0 and float(g.norm())>0 and float(bw.norm())>0 and rel<.04,(domain,maxdiff,rel)
    return dict(domain=domain,file=row['file'],forward_max_delta=maxdiff,second_loss_gradient_on_first_field=float(g.norm()),
                shared_head_gradient_norm=float(bw.norm()),analytic=float(analytic),central_difference=float(fd),
                relative_difference=rel,frozen_parameters=True)


if __name__=='__main__':
    configure('cuda')
    checks=[probe(d) for d in ('forced','dipred')]
    (ROOT/'results'/'window_gradients.json').write_text(json.dumps(checks,indent=2)+'\n')
    print(checks)
