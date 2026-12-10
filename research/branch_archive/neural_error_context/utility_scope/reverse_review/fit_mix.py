import argparse,json,time
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from mix import HERE,REV,dirs,design,transform
from train_repair import cache
from issued import bundle
from fit_reverse import rates
from fit_state import device
from state_data import file_hash
ROLES=('fit','sim_fit','source_selection','sim_validation','train','valid')
def split(track):
    return (['fit','sim_fit']+(['train'] if track=='expanded' else []),['source_selection','sim_validation']+(['valid'] if track=='expanded' else []))

def data(role,track):
    # Reconstruct true raw-forecast covariance, independent of the repair head's normalized path Gram.
    pack=bundle(role);x,z,y=pack['data'];ctx=cache(role,track,'signed')
    assert pack['rows'] == ctx['rows']
    f=ctx['parts'][0].cuda();gg=[];aa=[];ee=[]
    from observer_field import tile
    for i in range(0,len(x),10):
        zz=z[i:i+10].cuda();d=dirs(zz);res=tile(y[i:i+10].cuda()-zz[:,:,0])
        gg.append(d@d.transpose(-1,-2)/512);aa.append((res[...,None,:]*d).mean(-1));ee.append(res.square().mean(-1))
    g,a,e=map(torch.cat,(gg,aa,ee));r=pd.DataFrame(pack['rows']);r['base']=e.flatten(1).mean(1).cpu().numpy()
    unit=r.groupby(['domain','file']).base.mean().groupby('domain').mean()
    p=rates(pack['rows'])
    return dict(f=f,g=g,a=a,e=e,prob=p,units=torch.as_tensor(r.domain.map(unit).to_numpy(),device='cuda'),w=torch.as_tensor(p,device='cuda',dtype=torch.double),rows=pack['rows'])

def risk(g,a,e,c):return e-2*(a*c).sum(-1)+(c[...,None,:]@g@c[...,None]).squeeze(-1).squeeze(-1)

def prepare(ds,tr):
    mean=0;sq=0
    for r in tr:
        d=ds[r]
        for i in range(0,len(d['rows']),32):
            s=slice(i,i+32);f=design(d['f'][s]).double()
            w=d['w'][s]/len(tr)
            mean+=(f.mean((1,2,3))*w[:,None]).sum(0);sq+=(f.square().mean((1,2,3))*w[:,None]).sum(0)
    sd=(sq-mean.square()).clamp_min(1e-6).sqrt()
    return mean.float(),sd.float()

@torch.no_grad()
def evaluate(ds,roles,coef):
    tab=[]
    for r in roles:
        d=ds[r]
        for i in range(0,len(d['rows']),20):
            s=slice(i,i+20);c=coef(d['f'][s])
            loss=risk(d['g'][s],d['a'][s],d['e'][s],c).flatten(1).mean(1).cpu().numpy();base=d['e'][s].flatten(1).mean(1).cpu().numpy()
            for row,l,b in zip(d['rows'][s],loss,base):tab.append(dict(**row,role=r,mse=float(l),base=float(b)))
    tab=pd.DataFrame(tab)
    m=tab.groupby(['role','domain','file'])[['mse','base']].mean().groupby(['role','domain']).mean()
    return float(np.log((m.mse/m.base).groupby('role').mean()).mean()),tab

def ridge(track,ds,tr,va,mu,sd):
    p=len(mu)+1
    h=torch.zeros(6,p,6,p,device='cuda',dtype=torch.double);rhs=torch.zeros(6,p,device='cuda',dtype=torch.double)
    for r in tr:
        d=ds[r]
        for i in range(0,len(d['rows']),40):
            s=slice(i,i+40);f=transform(d['f'][s],mu,sd).reshape(-1,p-1).float()
            f=torch.cat([torch.ones_like(f[:,:1]),f],1);w=(d['w'][s]/d['units'][s]/len(tr)/160).repeat_interleave(160).float()
            g=d['g'][s].reshape(-1,6,6);a=d['a'][s].reshape(-1,6)
            rhs+=(a*w[:,None]).T@f
            for j in range(6):
                for k in range(j,6):
                    block=f.T@(f*(g[:,j,k]*w)[:,None])
                    h[j,:,k]+=block
                    if k!=j:h[k,:,j]+=block.T
    gm=h[:,0,:,0].cpu().numpy();rb=rhs[:,0].cpu().numpy();norm=max(np.trace(gm),1e-14)
    sol=minimize(lambda w:(w[1:]@gm@w[1:]-2*w[1:]@rb)/norm,np.full(7,1/7),jac=lambda w:np.r_[0.,(2*gm@w[1:]-2*rb)/norm],bounds=[(0,1)]*7,constraints=[dict(type='eq',fun=lambda w:w.sum()-1,jac=lambda w:np.ones(7))],method='SLSQP',options={'maxiter':500,'ftol':1e-14})
    assert sol.success,sol.message
    w=torch.as_tensor(sol.x,dtype=torch.float32,device='cuda');cs,tab=evaluate(ds,va,lambda f:w[1:].expand(*f.shape[:-1],6))
    torch.save(dict(weights=w.cpu(),criterion=cs),HERE/f'{track}_global.pt');tab.to_csv(HERE/f'{track}_global_windows.csv.gz',index=False)
    A=h.reshape(6*p,6*p);A=(A+A.T)/2;scale=float(A.diag().mean().clamp_min(1e-16));best=np.inf;rows=[]
    for lam in (.001,.01,.1,1.):
        coef=torch.linalg.solve(A+scale*lam*torch.eye(6*p,device='cuda',dtype=torch.double),rhs.reshape(6*p)).float().reshape(6,p).T.contiguous()
        bias,beta=coef[0],coef[1:]
        sc,tab=evaluate(ds,va,lambda f:(transform(f,mu,sd)@beta+bias).clamp(-2,2))
        rows.append(dict(lambda_relative=lam,criterion=sc))
        if sc<best:
            best=sc;torch.save(dict(mu=mu.cpu(),sd=sd.cpu(),beta=beta.cpu(),bias=bias.cpu(),regularization=lam,criterion=sc,normal_gram_scale=scale),HERE/f'{track}_ridge.pt');tab.to_csv(HERE/f'{track}_ridge_windows.csv.gz',index=False)
    pd.DataFrame(rows).to_csv(HERE/f'{track}_ridge_selection.csv',index=False)
    print(track,'global',cs,'ridge',best,flush=True)

def logistic(track,ds,tr,va,mu,sd):
    torch.manual_seed(42);rng=np.random.default_rng(42)
    beta=torch.zeros(122,7,device='cuda',requires_grad=True);bias=torch.zeros(7,device='cuda',requires_grad=True)
    best=np.inf;opt=torch.optim.AdamW([beta,bias],lr=.001);logs=[]
    fn=lambda f:(transform(f,mu,sd)@beta+bias).softmax(-1)[...,1:]
    for i in range(1201):
        row=dict(step=i)
        if i%150==0:
            sc,tab=evaluate(ds,va,fn);row['criterion']=sc
            if sc<best:
                best=sc;torch.save(dict(mu=mu.cpu(),sd=sd.cpu(),beta=beta.detach().cpu(),bias=bias.detach().cpu(),criterion=sc,step=i),HERE/f'{track}_logit.pt');tab.to_csv(HERE/f'{track}_logit_windows.csv.gz',index=False)
        if i<1200:
            val=[]
            for r in tr:
                d=ds[r];ix=rng.choice(len(d['rows']),12//len(tr),p=d['prob'])
                z=risk(d['g'][ix],d['a'][ix],d['e'][ix],fn(d['f'][ix])).flatten(1).mean(1)
                val.append((z/d['units'][ix]).mean())
            loss=torch.stack(val).mean();opt.zero_grad();loss.backward();grad=torch.nn.utils.clip_grad_norm_([beta,bias],3.)
            opt.param_groups[0]['lr']=.001 if i<800 else .00025;opt.step();row.update(loss=float(loss),gradient=float(grad))
        logs.append(row)
    pd.DataFrame(logs).to_csv(HERE/f'{track}_logit_curve.csv',index=False);print(track,'logit',best,flush=True)

if __name__=='__main__':
    arg=argparse.ArgumentParser();arg.add_argument('track',choices=['wake','expanded']);cfg=arg.parse_args()
    device();torch.set_num_threads(1);tr,va=split(cfg.track);t=time.perf_counter()
    ds={r:data(r,cfg.track) for r in tr+va};mu,sd=prepare(ds,tr);ridge(cfg.track,ds,tr,va,mu,sd);logistic(cfg.track,ds,tr,va,mu,sd)
    print('seconds',time.perf_counter()-t,flush=True)
