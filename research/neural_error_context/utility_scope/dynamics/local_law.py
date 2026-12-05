"""Within-window local transition identification and signed support validation."""
import torch
from transport_stencil import derivative,blocks,field

def cells(z):
    c=blocks(z)
    return c.reshape(*c.shape[:-1],2,64).transpose(-1,-2).contiguous()

def vector(z):
    return field(z.transpose(-1,-2).flatten(-2))

def stencil(seq,mean):
    u=seq-mean
    dx=derivative(u,-1);dy=derivative(u,-2)
    prev=seq-torch.cat((seq[:,:,:1],seq[:,:,:-1]),2)
    before=torch.cat((prev[:,:,:1],prev[:,:,:-1]),2)
    return torch.cat([cells(p) for p in (prev,before,u,dx,dy,derivative(dx,-1)+derivative(dy,-2))],-1)

def fit(x,lag):
    mean=x.mean(2,keepdim=True)
    f=stencil(x,mean)[:,2:-lag].permute(0,2,3,1,4,5).flatten(3,4)
    target=cells(x[:,:,2+lag:]-x[:,:,2:-lag]).permute(0,2,3,1,4,5).flatten(3,4)
    fm=f.mean(-2,keepdim=True);tm=target.mean(-2,keepdim=True)
    f=f-fm
    sd=f.square().mean(-2,keepdim=True).clamp_min(1e-10).sqrt()
    a=(f/sd).double();n=a.shape[-2]
    cov=a.transpose(-1,-2)@a/n
    rhs=a.transpose(-1,-2)@(target-tm).double()/n
    reg=.12*torch.eye(a.shape[-1],device=a.device)
    coef=torch.linalg.solve(cov+reg,rhs).float()/sd.transpose(-1,-2)
    bias=tm-fm@coef
    return mean,coef,bias

def evaluate(law,observed,issued,lag):
    mean,coef,bias=law
    # All query prefixes come from the single issued path once the observation boundary is crossed.
    seq=torch.cat((observed[:,:,-(lag+2):],issued),2)
    features=stencil(seq,mean)[:,2:2+issued.shape[2]]
    inc=features@coef[:,None]+bias[:,None]
    delta=seq[:,:,2:2+issued.shape[2]]-issued
    return vector(inc)+delta

def flat(z):return cells(z).flatten(-2)
def energy(z):return z.square().mean(-1).clamp_min(1e-16)
def angle(a,b):return ((a*b).mean(-1)/(energy(a)*energy(b)).sqrt()).clamp(-1,1)

def support(x):
    context=[]
    for lag in (1,4):
        law=fit(x[:,:,:12],lag)
        err=evaluate(law,x[:,:,:12],x[:,:,12:],lag)
        dv=x[:,:,12:]-x[:,:,12-lag:-lag]
        a=flat(err);d=flat(dv)
        rms=energy(a).mean(1,keepdim=True).sqrt()
        # Paired time origins are aggregated, never counted as separate files.
        bias=flat(err.mean(2,keepdim=True))
        context.append((rms,angle(a,d).mean(1,keepdim=True),bias))
    return context
