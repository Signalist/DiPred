"""Target-consistent diagnostics for distinct spatial and time structures."""
import numpy as np
import torch
from research.corrector_consistency.model import COS_FLOOR, MASK_THRESHOLD, neighbors
from research.corrector_residual_optimization.model import components
from .common import groups

TERMS=('MAG','DIR','VEL','ACC')


def geometry(r,y,scale):
    def spatial(z):
        length=torch.linalg.vector_norm(z,dim=1,keepdim=True)
        return length,z/length.clamp_min(scale*COS_FLOOR)
    m,n=spatial(r)
    v,w=spatial(y)
    mag=angle=count=0
    total=0
    for (a,b),(c,d),(p,q),(s,t) in zip(neighbors(m),neighbors(v),neighbors(n),neighbors(w)):
        mag=mag+((a-b)-(c-d)).square().flatten(1).sum(1)
        valid=((c>scale*MASK_THRESHOLD)&(d>scale*MASK_THRESHOLD)).squeeze(1)
        cos=(p*q).sum(1).clamp(-1,1)-(s*t).sum(1).clamp(-1,1)
        angle=angle+(cos.square()*valid).flatten(1).sum(1)
        count=count+valid.flatten(1).sum(1)
        total+=a[0].numel()
    e=r-y
    return dict(MAG=mag/total,DIR=angle/count.clamp_min(1),
                VEL=e.diff(dim=2).square().flatten(1).mean(1),
                ACC=e.diff(n=2,dim=2).square().flatten(1).mean(1))


def metrics(data,delta,scale):
    rows=[]
    for ix in torch.arange(len(data.cases)).split(12):
        r=delta[ix].double()
        y=data.y[ix].double()-data.p[ix].double()
        h=data.x[ix].double()-data.previous_p[ix].double()
        g=geometry(r,y,scale)
        g['true_boundary_RMS2']=(y[:,:,0]-h[:,:,-1]).square().flatten(1).mean(1)
        g['pred_boundary_RMS2']=(r[:,:,0]-h[:,:,-1]).square().flatten(1).mean(1)
        g['velocity_boundary_RMS2']=(data.y[ix,:,0].double()-data.x[ix,:,-1].double()).square().flatten(1).mean(1)
        rows.append(torch.stack(list(g.values()),1).cpu().numpy())
    arr=np.concatenate(rows)
    avg=np.stack([arr[ix].mean(0) for ix in groups(data.cases).values()]).mean(0)
    return dict(zip(g.keys(),map(float,avg)))


def math_checks(target,prior,pred):
    y=target[:3].detach().double()
    h=prior[:3].detach().double()
    yhat=y.clone().requires_grad_()
    same=geometry(yhat,y,1.)
    checks={}
    for k,value in same.items():
        grad,=torch.autograd.grad(value.mean(),yhat,retain_graph=True)
        checks[k]=dict(truth_loss=float(value.max()),truth_grad=float(grad.abs().max()))
        assert value.max()==0 and grad.abs().max()==0
    original=components(yhat,y,('magnitude','direction','velocity','acceleration'))
    for k,v in original.items():
        g,=torch.autograd.grad(v,yhat,retain_graph=True)
        checks['original_'+k]=dict(truth_loss=float(v),truth_grad_norm=float(g.norm()))
    r=pred[:3].detach().double().requires_grad_()
    err=r-y
    g0,=torch.autograd.grad(err.square().mean(),r,retain_graph=True)
    for name,v in geometry(r,y,1.).items():
        gi,=torch.autograd.grad(v.mean(),r,retain_graph=True)
        checks[name].update(fitted_grad_norm=float(gi.norm()),mse_cosine=float((gi*g0).sum()/(gi.norm()*g0.norm()).clamp_min(1e-30)))
        assert torch.isfinite(gi).all()
    joined=torch.cat([h[:,:,-2:],r],2)
    truth=torch.cat([h[:,:,-2:],y],2)
    zero=torch.cat([torch.zeros_like(h[:,:,-2:]),err],2)
    for n in (1,2):
        discrepancy=(joined.diff(n=n,dim=2)-truth.diff(n=n,dim=2)-zero.diff(n=n,dim=2)).abs().max()
        assert discrepancy<1e-12
        checks[f'anchor_cancel_{n}']=float(discrepancy)
    return checks
