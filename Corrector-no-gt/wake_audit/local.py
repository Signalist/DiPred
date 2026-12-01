"""Prefix-local modal and harmonic forecasts. The only input is a twenty-snapshot velocity history."""
import math
import torch


def time_matrix(x):
    if x.ndim != 5 or x.shape[1:3] != (2,20):
        raise ValueError('expected batch by two velocity components by twenty frames by height by width')
    return x.transpose(1,2).flatten(2)


def fields(z,x):
    return z.reshape(len(x),-1,2,*x.shape[-2:]).transpose(1,2).contiguous()


def prefix_dmd(x,horizon,rank,regularization,unitary):
    z=time_matrix(x).double()
    center=z.mean(1,keepdim=True)
    a=z-center
    val,left=torch.linalg.eigh(a @ a.transpose(1,2))
    val=val[:,-rank:].clamp_min(0)
    scale=val[:,-1:].clamp_min(1.e-22)
    sv=val.clamp_min(scale*1.e-10).sqrt()
    basis=(left[:,:,-rank:].transpose(1,2) @ a)/sv[:,:,None]
    # Rows span the prefix POD subspace. Null components are suppressed deterministically.
    basis=basis*(val>scale*1.e-10)[:,:,None]
    coords=a @ basis.transpose(1,2)
    past,following=coords[:,:-1],coords[:,1:]
    cross=past.transpose(1,2) @ following
    eye=torch.eye(rank,device=x.device,dtype=z.dtype)[None]
    if unitary:
        u,_,vh=torch.linalg.svd(cross,full_matrices=False)
        step=u @ vh
    else:
        cov=past.transpose(1,2) @ past
        beta=regularization*scale[:,:,None]+1.e-22
        fit=torch.linalg.solve(cov+beta*eye,cross)
        u,s,vh=torch.linalg.svd(fit,full_matrices=False)
        step=(u*s.clamp(max=1)[:,None,:]) @ vh
    powers=eye.expand(len(x),rank,rank)[:,None]
    jump=step[:,None]
    while powers.size(1)<=horizon:
        powers=torch.cat((powers,powers @ jump),1)
        jump=jump @ jump
    predicted=(coords[:,-1:,None,:] @ powers[:,1:horizon+1]).squeeze(2)
    return fields((center+predicted @ basis).to(x.dtype),x)


def harmonic(x,horizon,regularization,decay):
    z=time_matrix(x)
    center=z.mean(1,keepdim=True)
    a=z-center
    # Variable projection: profile over angular frequency, eliminate the spatial coefficients.
    w=torch.linspace(.015,math.pi-.015,256,device=x.device)
    phases=w[:,None]*torch.arange(20,device=x.device)
    design=torch.stack((phases.cos(),phases.sin()),-1)
    mean=design.mean(1,keepdim=True)
    design=design-mean
    gram=design.transpose(1,2) @ design
    inv=torch.linalg.inv(gram+20*regularization*torch.eye(2,device=x.device))
    prop=inv @ design.transpose(1,2)
    # Evaluate the profiled ridge loss in the small temporal Gram matrix.
    smoother=design @ prop
    g=a @ a.transpose(1,2)
    score=g.flatten(1) @ smoother.flatten(1).T
    ix=score.argmax(1)
    coef=prop[ix] @ a
    future=torch.arange(1,horizon+1,device=x.device)
    phase=w[ix,None]*(19+future[None])
    future_design=torch.stack((phase.cos(),phase.sin()),-1)-mean[ix]
    model=future_design @ coef
    if decay:
        model=model*torch.exp(-future/float(decay))[None,:,None]
    return fields(center+model,x)
