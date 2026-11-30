"""Common-history FP64 intervention. Inputs are (sample, component, time, height, width)."""
import torch


def pair(center, direction):
    """Return positive, negative and norm-matched fields, and validity per sample/component."""
    p=center.to(torch.float64)
    z=direction.to(torch.float64)
    if p.shape!=z.shape or p.ndim!=5:
        raise ValueError('center and direction must have matching five-dimensional shapes')
    time=2
    axes=(2,3,4)
    anchor=p[:,:,:1]
    change=p-anchor
    offset=change.mean(time,keepdim=True)
    mu=anchor+offset
    pc=change-offset
    d=z-z.mean(time,keepdim=True)
    pc_energy=pc.square().sum(axes,keepdim=True)
    full=p.square().sum(axes,keepdim=True)
    usable=pc_energy>(64*torch.finfo(p.dtype).eps)**2*full
    # For truly static centers scaling their fluctuation cannot produce a nonzero norm.
    safe_energy=torch.where(usable,pc_energy,torch.ones_like(pc_energy))
    d=d-torch.where(usable,(d*pc).sum(axes,keepdim=True)/safe_energy,torch.zeros_like(pc_energy))*pc
    d=d-d.mean(time,keepdim=True)
    factor=((pc+d).square().sum(axes,keepdim=True)/safe_energy).sqrt()
    matched=mu+factor*pc
    valid=usable | (d.square().sum(axes,keepdim=True)==0)
    matched=torch.where(usable,matched,p)
    return p+d,p-d,matched,valid.flatten(1)


def self_test():
    gen=torch.Generator().manual_seed(1102)
    p=torch.randn(3,2,20,4,8,generator=gen,dtype=torch.float64)
    z=torch.randn(p.shape,generator=gen,dtype=torch.float64)
    for amp in (1.,1e-7,1e-11,0.):
        center=torch.ones_like(p)+amp*p
        plus,minus,energy,valid=pair(center,z)
        def variance(v):
            return (v-v.mean(2,keepdim=True)).square().mean((2,3,4))
        assert (plus.mean(2)-minus.mean(2)).abs().max()<1e-12
        assert (variance(plus)-variance(minus)).abs().max()<1e-12
        if amp:
            assert valid.all() and (variance(plus)-variance(energy)).abs().max()<1e-10
        else:
            assert not valid.any()
