"""Measure signed modal forecast agreement inside the observed twenty frames."""
import torch


def measurements(x,templates,bank,excluded=None):
    # Match donors using only the first half for this within-prefix check.
    first=x[:,:,:10].repeat(1,1,2,1,1)
    ids,alpha,ratio,_,_=templates.context(first,excluded)
    u=bank["modes"][ids]
    cov=bank["cov"][ids]
    def lag(n):
        s=(ratio*n).clamp(max=cov.shape[2]-1)
        i=s.long()
        def at(j):
            return cov.gather(2,j[:,:,None,None,None].expand(-1,-1,1,u.size(-1),u.size(-1))).squeeze(2)
        return torch.lerp(at(i),at((i+1).clamp(max=cov.shape[2]-1)),(s-i)[:,:,None,None])
    k0,k1,k2,k3=(lag(n) for n in range(4))
    var=2*k0-k1-k1.transpose(-2,-1)
    cross=2*k2-k1-k3
    var=var+torch.diag_embed(.15*var.diagonal(dim1=-2,dim2=-1).clamp_min(0)+
                             .02*k0.diagonal(dim1=-2,dim2=-1).mean(-1,keepdim=True).clamp_min(1e-8))
    blocks=x.reshape(len(x),2,4,5,32,64).mean(3)
    observed=blocks[:,:,1]-blocks[:,:,0]
    target=blocks[:,:,3]-blocks[:,:,2]
    d=torch.einsum('bs,bdsr->bdr',observed.flatten(1),u)
    est=(cross@torch.linalg.solve(var,d.unsqueeze(-1))).squeeze(-1)
    forecast=torch.einsum('bd,bdr,bdsr->bs',alpha,est,u).reshape_as(target)
    dot=(forecast*target).sum((-2,-1))
    prod=forecast.square().sum((-2,-1))*target.square().sum((-2,-1))
    return (dot/prod.clamp_min(1e-20).sqrt()).clamp(-1,1)
