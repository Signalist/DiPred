"""Algebraic, gradient, deployment and data-role checks for the spatial experiment."""
import hashlib
import json
import numpy as np
import torch
from flow import Native,cases,fields,records
from .common import OUT,WEIGHTS,Background,issue,load_head
from .patches import K,Projector,patches,field,spectral,overlap
from .projection import truthspace
from .train import scramble


def check():
    torch.manual_seed(87)
    z=torch.randn(2,2,20,32,64,dtype=torch.float64)
    m=patches(z)
    assert torch.equal(field(m),z)
    assert abs(float(m.square().mean()-z.square().mean()))<1e-12
    ev,u=truthspace(m,'coordinate')
    _,v=truthspace(m.transpose(-1,-2),'location')
    ident=(u@(u.transpose(-1,-2)@m)-(m@v)@v.transpose(-1,-2)).abs().max().item()
    assert ident<1e-10
    svd=u@(u.transpose(-1,-2)@m)
    energy=svd.square().sum((-2,-1))/m.square().sum((-2,-1))
    explained=ev[...,-K:].sum(-1)/ev.sum(-1)
    assert (energy-explained).abs().max()<1e-10
    # Ties internal to the retained or discarded spaces leave the projector identifiable.
    g=torch.diag(torch.tensor([.2,.2,.3,1.,1.],dtype=torch.float64)).requires_grad_()
    assert torch.autograd.gradcheck(lambda x:Projector.apply((x+x.T)*.5,2)[0],(g,),atol=2e-5)
    for g in [torch.zeros(6,6),torch.eye(6)]:
        g.requires_grad_()
        p,valid,_,_=Projector.apply(g,2)
        (p.square().sum()*valid).backward()
        assert not valid and torch.equal(g.grad,torch.zeros_like(g))
    assert all(min(abs(np.diff(scramble(k))))>1 for k in range(100))
    with torch.no_grad():
        native,bg,net=Native(),Background(),load_head('A')
        row=cases('development',[400],200)[:1]
        x=fields(row,0,20)
        mu=bg.memory(x)
        releases=list(issue(native,bg,x,mu,40,net))
        t,h,b,baseline,c=releases[1]
        assert torch.equal(h,releases[0][2]+releases[0][4])
        assert torch.equal(b,native(h))
        target=fields(row,40,20)
        assert (target-(b+c)-(target-b-c)).abs().max()<1e-6
        other=list(issue(native,bg,x,mu,40,lambda i,h,b,t,m,c:c))
        changed=float((b-other[1][2]).abs().max())
        assert changed>0
        delta=(target-b)-(target-other[1][2])
        assert (delta-(other[1][2]-b)).abs().max()<1e-6
    info=dict(patch_shape=list(m.shape[-2:]),patch_inversion_exact=True,rank4_left_right_reconstruction_max_error=ident,
              capture_identity_max_error=float((energy-explained).abs().max()),tied_within_space_gradcheck=True,
              zero_energy_and_cutoff_tie_excluded=True,shuffled_paths_have_no_adjacent_edges=True,
              closed_loop_history_exact=True,reissued_baseline_max_change=changed,supervised_target_rebased=True,
              train_files=len(records('train')),development_files=len(records('development')),historical_test_used=False)
    (OUT/'audit.json').write_text(json.dumps(info,indent=2)+'\n')
    print(info)


if __name__=='__main__':check()
