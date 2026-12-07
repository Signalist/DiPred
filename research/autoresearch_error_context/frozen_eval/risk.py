"""Fixed full-field laws; all distribution fitting uses complete training trajectories only."""
import hashlib
import torch
from torch.nn import functional as F
from scores import queries

def rms(t,dim):
    return (t.square().mean(dim)+1e-12).sqrt()

def smooth(v):
    shape=v.shape
    a=v.reshape(-1,1,*shape[-2:])
    return F.avg_pool2d(F.pad(a,(3,3,3,3),mode='replicate'),7,1).reshape(shape)

def units(x,support):
    base=(smooth((x-x.mean(2,keepdim=True)).square().mean(2))+.000001).sqrt()
    # Observed errors in the two registered prefix tasks. No future truth in this scale.
    prefix=(smooth(support[:,:,:,0].square().mean((2,3)))+.000001).sqrt()
    return base[:,:,None],prefix[:,:,None]

def chol_corr(c):
    d=c.diagonal().clamp_min(1e-12).rsqrt()
    corr=c*d[:,None]*d[None,:]
    eye=torch.eye(len(c),device=c.device,dtype=c.dtype)
    return torch.linalg.cholesky(.95*corr+.05*eye).float()

def fit_law(iteration,forecast):
    # Every file contributes a total weight of one, regardless of its number of starts.
    normalized=[];weight=[];energy=[0,0];direct=[];count=0
    for z,w in iteration:
        x,y,s=(z[k].cuda() for k in ('x','y','support'))
        p=forecast(z)
        err=y-p
        scales=units(x,s)
        for j,sc in enumerate(scales):
            values=(err/sc).square().mean((-1,-2))
            energy[j]+=(values*w[:,None,None]).sum(0)
        scale=scales[0]
        normalized.append((err/scale).cpu());weight.append(w.cpu())
        query_unit=channel_unit(scale)
        direct.append(((queries(y)-queries(p))/query_unit).cpu())
        count+=float(w.sum())
    weight=torch.cat(weight).cuda()/count
    d=torch.cat(direct).cuda()
    mean=(weight[:,None]*d).sum(0)
    cov=(d-mean).T@(weight[:,None]*(d-mean))
    dchol=torch.linalg.cholesky(cov+torch.eye(6,device=d.device)*1e-8)
    a=torch.cat(normalized).cuda()
    a-=torch.einsum('n,ncthw->cthw',weight,a)
    a/=torch.einsum('n,ncthw->cthw',weight,a.square()).clamp_min(1e-10).sqrt()
    a*=weight.sqrt()[:,None,None,None,None]
    factors=[]
    for dim in (1,2,3,4):
        mat=a.movedim(dim,0).reshape(a.shape[dim],-1)
        factors.append(chol_corr(mat@mat.T/mat.shape[1]))
    return dict(scale=[(e/count).sqrt()[None,:,:,None,None] for e in energy],
        factors=factors,donor=a.flatten(1),direct_mean=mean,direct_chol=dchol)

def channel_unit(scale):
    ch=scale.mean((2,3,4))
    return ch[:,[0,0,0,1,0,1]]

def lift(mu,v):
    # Disjoint block shifts realize the sampled task vector, including the maximum.
    out=mu[None].expand(32,*mu.shape).clone()
    delta=v-queries(mu)[None]
    for ch,t,a,b,j in [(0,slice(0,5),4,20,0),(0,slice(-5,None),24,40,1),
        (0,slice(-5,None),44,60,2),(1,slice(0,5),4,20,3),(1,slice(-5,None),24,40,5)]:
        out[:,:,ch,t,8:24,a:b]+=delta[:,:,j,None,None,None]
    out[:,:,0,-5:,8:24,4:20]+=(delta[:,:,4]+delta[:,:,2])[:,:,None,None,None]
    assert torch.allclose(queries(out),v,atol=3e-6,rtol=2e-5)
    return out

def members(x,support,base,mu,law,row):
    assert len(x)==1
    seed=int(hashlib.sha256(str((row['domain'],row['file'],row['origin'],row['rate'])).encode()).hexdigest()[:8],16)
    g=torch.Generator(device=x.device).manual_seed(seed)
    white=torch.randn((32,*x.shape[1:]),device=x.device,generator=g)
    correlated=white
    for dim,L in enumerate(law['factors'],1):
        correlated=(correlated.movedim(dim,-1)@L.T).movedim(-1,dim)
    scales=[u*s for u,s in zip(units(x,support),law['scale'])]
    # All three dependence arms have unit marginal variance before applying scale.
    eps=torch.randn(32,law['donor'].shape[0],device=x.device,generator=g)
    joint=(eps@law['donor']).reshape_as(white)
    independent=white
    outs={}
    for key,center,noise,sc in [('ridge_sep',base,correlated,0),('center_sep',mu,correlated,0),
          ('center_independent',mu,independent,0),('prefix_sep',mu,correlated,1),
          ('center_fullcorr',mu,joint,0),('prefix_fullcorr',mu,joint,1)]:
        outs[key]=queries(center[None]+noise[:,None]*scales[sc][None])
    normal=torch.randn(32,6,device=x.device,generator=g)
    vals=queries(mu)[None]+(law['direct_mean']+normal@law['direct_chol'].T)[:,None]*channel_unit(units(x,support)[0])[None]
    outs['direct_task']=queries(lift(mu,vals))
    return outs
