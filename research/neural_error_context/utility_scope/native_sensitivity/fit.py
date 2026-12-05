"""Weight domain and file equally; solve the prespecified ordinary and derivative readouts exactly."""
import argparse,hashlib,json,os,time
from pathlib import Path
import numpy as np,pandas as pd,torch
from sv_paths import HERE,ALLOWED,weights,sha
from fit_state import device

ARMS=('physical','extra_physical','native','absolute','donor','shift')
LAMBDAS=(.03,.003,.3)

def load(role):
    if role not in ALLOWED:raise ValueError(role)
    p=Path(os.getenv('DIPRED_SENS_CACHE','/tmp/dipred-native-vjp-pilot'))/(role+'.pt')
    assert sha(p)==json.loads((HERE/(role+'_identity.json')).read_text())['sha256']
    return torch.load(p,map_location='cpu')

def donor_indices(d):
    p=d['physics'].mean((1,2,3,4)).numpy();value=p[:,12]
    meta=pd.DataFrame(d['rows']);out=[]
    for i,r in meta.iterrows():
        mask=(meta.file!=r.file)&(meta.domain==r.domain)&(meta.rate==r.rate)
        ix=np.flatnonzero(mask.to_numpy());assert len(ix)>0;out.append(ix[np.argmin(abs(value[ix]-value[i]))])
    return out

def design(p,s,arm,donor=None):
    if arm=='physical':return p
    if arm=='extra_physical':s=p[...,:s.shape[-1]].square()
    if arm=='absolute':s=s.abs()
    if arm=='donor':s=s[donor]
    if arm=='shift':s=s.reshape(*s.shape[:-1],2,2,10).flip(-2).flatten(-3).roll((1,3),(3,4))
    return torch.cat((p,s),-1)

def flat(x):
    # Treat velocity components and five-frame lead blocks as separate regression groups.
    return x.permute(1,2,0,3,4,5).reshape(8,-1,x.shape[-1])
def undo(x,n):
    return x.reshape(2,4,n,4,8).permute(2,0,1,3,4)
def mats(d,arm):
    x=design(d['physics'],d['sensitivity'],arm,d.get('donor'))
    return flat(x).cuda().double()
def norm(x,mu,sd):
    z=((x-mu)/sd).clamp(-8,8)
    return torch.cat((torch.ones_like(z[:,:,:1]),z),2)

def estimate(ds,arm,lam):
    p=torch.cat([mats(ds[r],arm) for r in ALLOWED[:2]],1)
    mass=torch.cat([torch.tensor(.5*weights(ds[r]['rows']),device='cuda').repeat_interleave(32)/32 for r in ALLOWED[:2]])[None,:,None]
    mu=(p*mass).sum(1,keepdim=True);sd=((p-mu).square()*mass).sum(1,keepdim=True).clamp_min(.0009).sqrt()
    p=norm(p,mu,sd);cols=p.size(2);z={}
    for k in ('scale','D','D2','E','DE'):
        z[k]=torch.cat([flat(ds[r][k][...,None]).cuda().double() for r in ALLOWED[:2]],1)
    sc,g,g2,e,de=[z[k] for k in ('scale','D','D2','E','DE')]
    def gram(w):return p.transpose(1,2)@(p*mass*w)
    def rhs(w):return p.transpose(1,2)@(mass*w)
    aa,ab,bb=gram(sc.square()),gram(sc*g),gram(g2)
    mat=torch.cat((torch.cat((aa,ab),2),torch.cat((ab,bb),2)),1)
    def solve(m,y):
        ridge=m.diagonal(dim1=1,dim2=2).clamp_min(1e-14)
        # Per-feature diagonal scales give each group a dimensionless regularization.
        return torch.linalg.solve(m+lam*torch.diag_embed(ridge)+torch.eye(m.shape[-1],device='cuda')*1e-14,y)
    beta=solve(mat,torch.cat((rhs(sc*e),rhs(de)),1)).squeeze(2)
    util=solve(gram(sc.pow(4)),rhs(sc.square()*2*de)).squeeze(2)
    return dict(arm=arm,lam=lam,mu=mu.float().cpu(),sd=sd.float().cpu(),beta=beta.float().cpu(),utility=util.float().cpu(),columns=cols)

def apply(model,p,s,obs,donor=None):
    n=len(p);arr=norm(flat(design(p,s,model['arm'],donor)).to(p.device),model['mu'].to(p.device),model['sd'].to(p.device))
    ncols=model['columns'];b=model['beta'].to(p.device);u=model['utility'].to(p.device)
    proj=lambda v:undo(torch.einsum('inl,il->in',arr,v),n)
    offset=obs['scale']*proj(b[:,:ncols]);mult=proj(b[:,ncols:]);utility=obs['known']+obs['scale'].square()*proj(u)
    return offset,mult,utility

def evaluate(model,d,role):
    a,k,u=apply(model,d['physics'],d['sensitivity'],d,d['donor']);truth=d['known']+2*d['DE']
    mse=d['E2']+a.square()+2*a*k*d['D']+k.square()*d['D2']-2*(a*d['E']+k*d['DE'])
    pooled=lambda v:v.mean((1,3,4))
    U=pooled(truth);V=pooled(u);N=pooled(d['known']);g=pooled(mse);base=pooled(d['E2'])
    tc=pooled((u-truth).square());nc=pooled((d['known']-truth).square());gate=pooled(truth*(u>0));known_gate=pooled(truth*(d['known']>0))
    out=[]
    for i,row in enumerate(d['rows']):
        for label,sl in [('full',slice(None)),('first5',slice(0,1)),('mid6_10',slice(1,2)),('mid11_15',slice(2,3)),('last5',slice(3,4))]:
            tru=U[i,sl].mean().item();pred=V[i,sl].mean().item();zero=N[i,sl].mean().item()
            out.append(dict(**row,role=role,arm=model['arm'],penalty=model['lam'],segment=label,mse=g[i,sl].mean().item(),affine=base[i,sl].mean().item(),
                        utility_truth=tru,utility_pred=pred,utility_base=zero,utility_error=(pred-tru)**2,utility_error_base=(zero-tru)**2,
                        tile_utility_mse=tc[i,sl].mean().item(),surrogate_tile_mse=nc[i,sl].mean().item(),tile_routing_gain_vs_T=gate[i,sl].mean().item(),surrogate_gain_vs_T=known_gate[i,sl].mean().item()))
    return out

def main():
    device();ds={r:load(r) for r in ALLOWED};runs=[];outs=[];models={}
    for r,d in ds.items():d['donor']=donor_indices(d)
    for lam in LAMBDAS:
        for name in ARMS:
            start=time.perf_counter();model=estimate(ds,name,lam);torch.cuda.synchronize()
            if lam==.03:models[name]=model
            for r in ALLOWED[2:]:outs.extend(evaluate(model,ds[r],r))
            runs.append(dict(arm=name,penalty=lam,coefficients=model['beta'].numel()+model['utility'].numel(),seconds=time.perf_counter()-start))
            print('complete',name,lam,flush=True)
    pd.DataFrame(outs).to_csv(HERE/'window_metrics.csv.gz',index=False);pd.DataFrame(runs).to_csv(HERE/'regression_budget.csv',index=False)
    torch.save(models,HERE/'readouts.pt')
if __name__=='__main__':main()
