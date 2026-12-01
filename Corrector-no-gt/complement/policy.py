"""Legal covariates and reduced-order readouts from the initial forecast and the phase reference."""
import json
import numpy as np
import torch
from conditional_rollout.memory import flatten, unflatten
from conditional_rollout.policy import stage
from conditional_rollout.data import WEIGHTS as PREVIOUS
from .data import WEIGHTS

def expand(a):
    return a[:,None,None,None,None]

def proj(field, ctx):
    return (flatten(field)-ctx['mean'][:,None])@ctx['basis']

def perp(z):
    return torch.stack((-z[...,1],z[...,0]),dim=-1)

def polar(z, v):
    normal=z.square().sum((1,2)).clamp_min(1.e-8)
    return (z*v).sum((1,2))/normal,(perp(z)*v).sum((1,2))/normal

def descriptors(x, ref, b):
    """Use sign and order only in the full model. Scale field descriptors by prefix RMS."""
    u=ref['unit']
    r=ref['R'][:,:,:20]
    z=proj(x,ref)
    zr=proj(r,ref)
    zb=proj(b,ref)
    za=z[:,:5].mean(1,keepdim=True)
    zz=z[:,-5:].mean(1,keepdim=True)
    radial,angular=polar(za,zz-za)
    prefix=[u.log(),ref['rate'],ref['misfit'],ref['spread'],ref['dist'],ref['support'],radial,angular,
            (z.square().mean((1,2)).sqrt()/u)/64]
    zmean=zr.mean(1,keepdim=True)
    bmean=zb.mean(1,keepdim=True)
    offset=b.mean(2,keepdim=True)-r.mean(2,keepdim=True)
    norm=flatten(offset).square().mean((1,2)).sqrt()/u
    radial0,phase0=polar(zmean,bmean-zmean)
    avg=prefix+[radial0,phase0,norm]
    rdiff=(zr[:,-5:].mean(1,keepdim=True)-zr[:,:5].mean(1,keepdim=True))
    bdiff=(zb[:,-5:].mean(1,keepdim=True)-zb[:,:5].mean(1,keepdim=True))
    radial1,phase1=polar(zmean,bdiff-rdiff)
    order=avg+[radial1,phase1,flatten((b-b.mean(2,keepdim=True))-(r-r.mean(2,keepdim=True))).square().mean((1,2)).sqrt()/u]
    # Fixed-size candidate fields live outside the chosen two-dimensional plane.
    slope=(b[:,:,-5:].mean(2,keepdim=True)-b[:,:,:5].mean(2,keepdim=True))-(r[:,:,-5:].mean(2,keepdim=True)-r[:,:,:5].mean(2,keepdim=True))
    def outside(field):
        f=flatten(field)
        return f-(f@ref['basis'])@ref['basis'].transpose(1,2)
    return {k:torch.stack(v,1) for k,v in [('prefix',prefix),('mean',avg),('ordered',order)]},outside(offset),outside(slope)

def orderless_descriptors(x,ref,b):
    features,offset,_=descriptors(x,ref,b)
    delta=b-ref['R'][:,:,:20]
    fluct=delta-delta.mean(2,keepdim=True)
    std=fluct.square().mean(2,keepdim=True).sqrt()
    flat=flatten(std)
    uv=ref['basis']
    z=proj(ref['R'][:,:,:20],ref).mean(1,keepdim=True)
    a,p=polar(z,flat@uv)
    norm=flat.square().mean((1,2)).sqrt()/ref['unit']
    cov=torch.cat([features['mean'],torch.stack([a,p,norm],1)],1)
    return cov,offset,flat-(flat@uv)@uv.transpose(1,2)

def candidate_fields(ref,t,offset,slope,mode):
    r=ref['R'][:,:,t:t+20]
    z=proj(r,ref)
    U=ref['basis'].transpose(1,2)
    vectors=[z@U,perp(z)@U]
    if mode!='prefix':
        vectors.append(offset.expand(-1,20,-1))
    if mode=='ordered':
        vectors.append(slope.expand(-1,20,-1))
    return torch.stack(vectors,dim=1)

def second_moments(fields, target, u):
    f=fields.flatten(2)/u[:,None,None]
    v=flatten(target).flatten(1)/u[:,None]
    return (f@f.transpose(1,2))/f.shape[2],(f@v[:,:,None]).squeeze(2)/f.shape[2]

def ridge(features,lhs,rhs,alpha):
    """Fit a conditional linear combination of fields under their empirical Gram matrix."""
    X=np.asarray(features,dtype='f8')
    mu=X.mean(0)
    std=X.std(0).clip(1.e-5)
    x=np.column_stack((np.ones(len(X)),np.clip((X-mu)/std,-4,4)))
    a=np.einsum('ni,nj,nkl->ikjl',x,x,lhs,optimize=True)
    b=np.einsum('ni,nk->ik',x,rhs,optimize=True)
    width=b.size
    cov=a.reshape(width,width)/len(x)
    penalty=np.tile(np.maximum(np.diag(lhs.mean(0)),.0001),x.shape[1])
    regular=np.maximum(penalty*alpha,1.e-8)
    w=np.linalg.solve(cov+np.diag(regular),b.ravel()/len(x)).reshape(b.shape)
    return dict(mu=mu.tolist(),std=std.tolist(),coef=w.tolist())

def coefficients(x,model):
    def tensor(a):
        return x.new_tensor(a)
    scaled=((x-tensor(model['mu']))/tensor(model['std'])).clamp(-4,4)
    return torch.cat((x.new_ones((len(x),1)),scaled),dim=1)@tensor(model['coef'])

def correction(x,ref,offset,slope,model,mode,t):
    fields=candidate_fields(ref,t,offset,slope,mode)
    w=coefficients(x,model).clamp(-1,1)
    return unflatten((w[:,:,None,None]*fields).sum(1))

def legacy_weight(ref,b,r,t,k):
    size=flatten(r-b).square().mean((1,2)).add(1.e-15).sqrt()/ref['unit']
    v=torch.stack([torch.ones_like(size),(ref['misfit']/.15-1).clamp(-1,2),
                   (size/.25-1).clamp(-1,2),(ref['spread']/.05-1).clamp(-1,2)],dim=1)
    return (v@k[stage(t)]).clamp(-.5,1.25)*ref['support']

def old_weights(seed):
    return torch.tensor(json.loads((PREVIOUS/f'adaptblend_{seed}.json').read_text())['weights'],device='cuda')[:,0]

def risk_features(ref,h,b,r,t):
    u=ref['unit']
    z=proj(r,ref)
    diff=proj(b,ref)-z
    a,p=polar(z,diff)
    d=flatten(b-r)
    level=d.mean(1,keepdim=True)
    mag=level.square().mean((1,2)).sqrt()/u
    dyn=(d-level).square().mean((1,2)).sqrt()/u
    previous=flatten(b[:,:,:1]-h[:,:,-1:]).square().mean((1,2)).sqrt()/u
    v=torch.stack([mag,dyn,a,p,previous,ref['rate'],ref['spread'],ref['misfit'],ref['dist'],ref['support']],dim=1)
    return v
