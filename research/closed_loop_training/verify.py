"""Parity and directional derivatives at real first and second publications."""
import torch
from .core import Endpoints, OUT, cases, dump, module_hash, network, step
from research.predictive_coupling.model import Projection, inputs

def main():
    ep=Endpoints()
    uv,_=cases('fit')
    x=uv[[4,16],:,:20].cuda().contiguous()
    y=uv[[4,16],:,40:60].cuda()
    model=network('inverse',42)
    before=module_hash(ep.n,ep.corr)
    b0,s0=ep.fields('corr',x,x,0)
    p0=model.field(x,torch.zeros_like(x),b0,s0,0).detach().requires_grad_()
    labels=[]
    hook=ep.n.predictor.net.register_forward_pre_hook(lambda _,a:labels.append(int(a[1][0])))
    b,s=ep.fields('corr',x,p0,1)
    hook.remove()
    with torch.no_grad():
        old=ep.base.issue('corr',x,p0.detach(),1)
        raw=ep.n(p0.detach())
    assert labels==[99,66,33,0]
    torch.testing.assert_close(b,raw,atol=0,rtol=0)
    torch.testing.assert_close(s,old,atol=2e-8,rtol=2e-6)
    def objective(a):
        p,_,_=step(ep,model,'corr',x,a,a-b0,1)
        return (p.double()-y.double()).square().mean()
    loss=objective(p0)
    grad=torch.autograd.grad(loss,p0)[0]
    # Smooth field and loss-aligned directions avoid tiny random-direction cancellation.
    direction=grad/grad.square().mean().sqrt()
    trend=(p0-x).detach()
    trend=trend/trend.square().mean().sqrt()
    checks=[]
    for name,v in [('loss_gradient',direction),('physical_change',trend)]:
        tangent=(grad.double()*v.double()).sum().item()
        for eps in (1e-4,3e-5,1e-5):
            with torch.no_grad(): slope=((objective(p0+eps*v)-objective(p0-eps*v))/(2*eps)).item()
            checks.append(dict(direction=name,epsilon=eps,autograd=tangent,central=slope,
                               relative=abs(slope-tangent)/max(abs(tangent),1e-12)))
        assert min(c['relative'] for c in checks if c['direction']==name)<.025,checks
    with torch.no_grad(): improved=float(objective(p0-1e-5*direction)-loss)
    assert improved<0 and before==module_hash(ep.n,ep.corr)
    assert all(not p.requires_grad and p.grad is None for m in (ep.n,ep.corr) for p in m.parameters())
    # Validate the previous study's exact inverse and its collapsed field map,
    # including gradients of context, residual and all learned weights.
    prev=Projection('coupled').cuda().double()
    c,r=inputs(p0.detach(),b.detach(),s.detach(),p0.detach()-b0,1)
    c=c[::97].double().detach().requires_grad_();r=r[::97].double().detach().requires_grad_()
    a=prev(c,r)
    bias,d,g=prev.maps(c)
    dt=d.transpose(1,2)
    W=g@torch.linalg.solve(dt@d+torch.eye(4,device=d.device,dtype=d.dtype),dt)
    z=bias+(W@r.unsqueeze(2)).squeeze(2)
    variables=(c,r,*prev.parameters())
    aa=torch.autograd.grad(a.square().sum(),variables)
    zz=torch.autograd.grad(z.square().sum(),variables)
    discrepancy=max(float((u-v).abs().max()) for u,v in zip(aa,zz))
    assert float((a-z).abs().max())<1e-9 and discrepancy<1e-9
    dump(OUT/'parity.json',dict(native_max=float((b-raw).abs().max()),corr_max=float((s-old).abs().max()),
        denoising_labels=labels,all_frozen=True,frozen_state_sha256=before,finite_difference=checks,
        actual_loss_change=improved,fold_output=float((a-z).abs().max()),fold_gradient=discrepancy,
        smallest_step=1e-5,affine_path='no full derivative: tree inplace_predict and detached reverse observer',
        native=ep.n.provenance()))
    print(checks,flush=True)

if __name__=='__main__':main()
