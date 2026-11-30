"""Compare the input distribution and the gradient objective with identical 12 coefficients."""
import argparse
import json
import time
import numpy as np
import torch
from reliability.backbone import configure
from long_piv import backbone, correction
from residual_evolution.propagate import stage
from .data import OUT,WEIGHTS,dataset,array,save

def issue(b,ref,k,t):
    m,a=correction.features(b,ref)
    cm,ca=k[stage(t)].unbind()
    return b+cm[None,:,None,None,None]*m+ca[None,:,None,None,None]*a

def clip(k):
    with torch.no_grad():
        k[:,0].clamp_(0,1)
        k[:,1].clamp_(-1,1)
    return k

def pack(role,count):
    rows=dataset(role)
    from .data import path
    x=array(rows,'x')
    y=torch.from_numpy(np.stack([np.load(path(r,'y'),mmap_mode='r')[:,:count] for r in rows])).cuda()
    return x,y

def unit(x):
    return x.square().sum(1,keepdim=True).mean((2,3,4),keepdim=True).clamp_min(1e-10)

@torch.no_grad()
def least_squares(net,x,y,k):
    moments=torch.zeros(3,2,2,2,device=x.device,dtype=torch.float64)
    for bx,by in zip(x.split(8),y.split(8)):
        h=bx; ref=h.mean(2,keepdim=True); scale=unit(bx)
        for t in range(0,200,20):
            b=net(h)
            residual=by[:,:,t:t+20]-b
            for j,z in enumerate(correction.features(b,ref)):
                e=residual.mean(2,keepdim=True) if j==0 else residual
                moments[stage(t),j,:,0]+=(z*e/scale).mean((2,3,4)).double().sum(0)
                moments[stage(t),j,:,1]+=(z.square()/scale).mean((2,3,4)).double().sum(0)
            h=issue(b,ref,k,t)
    return clip((moments[...,0]/moments[...,1].clamp_min(1e-15)).float())

def optimize(net,x,y,initial,detach,steps=120):
    gen=np.random.default_rng(395)
    k=initial.clone().requires_grad_()
    optim=torch.optim.Adam([k],lr=.012)
    losses=[]
    for step in range(steps):
        ids=gen.integers(len(x),size=8); h=x[ids]; target=y[ids]
        ref=h.mean(2,keepdim=True); scale=unit(h); risk=0.
        for t in range(0,200,20):
            b=net(h);h=issue(b,ref,k,t)
            risk=risk+((h-target[:,:,t:t+20]).square()/scale).mean()/10
            if detach: h=h.detach()
        optim.zero_grad();risk.backward();torch.nn.utils.clip_grad_norm_([k],1.)
        optim.step();clip(k)
        if step==79:
            optim.param_groups[0]['lr']=.004
        losses.append(float(risk.detach()))
    return k.detach(),losses

def gradcheck(net,x,coeff):
    first=coeff.clone().requires_grad_()
    mu=x.mean(2,keepdim=True)
    state=issue(net(x),mu,first,0)
    loss=net(state).square().mean()
    g=torch.autograd.grad(loss,first)[0]
    direction=torch.zeros_like(first);direction[0,0,0]=1.
    def risk(k):
        return net(issue(net(x),mu,k,0)).square().mean().item()
    fd=(risk(coeff+.002*direction)-risk(coeff-.002*direction))/.004
    analytic=(g*direction).sum().item()
    assert torch.isfinite(g).all() and g.abs().max()>0 and abs(fd-analytic)<max(5e-6,.06*abs(analytic))
    assert all(not p.requires_grad and p.grad is None for p in net.parameters())
    return dict(later_only_gradient=float(g.norm()),analytic=analytic,finite_difference=fd,backbone_gradient_tensors=0)

def train(seed):
    configure()
    x,y=pack('fit',200)
    net=backbone.load('cylinder',seed)
    k=torch.zeros(3,2,2,device='cuda')
    fitted={'native':k,'archive':correction.load('cylinder',seed).coeff[:,:2]}
    for i in range(4):
        k=least_squares(net,x,y,k)
        fitted['ls'+str(i+1)]=k
    checks=gradcheck(net,x[:4],fitted['ls1'])
    logs={}
    for detach,name in [(True,'detached'),(False,'unrolled')]:
        fitted[name],logs[name]=optimize(net,x,y,fitted['ls1'],detach)
    save(WEIGHTS/f'center_{seed}.json',{key:v.tolist() for key,v in fitted.items()})
    save(OUT/f'center_fit_{seed}.json',dict(gradient=checks,losses=logs))
    print('center',seed,checks,flush=True)

@torch.no_grad()
def evaluate(seed):
    import pandas as pd
    from .data import path
    from residual_evolution.score import window_stats
    net=backbone.load('cylinder',seed)
    ks={n:torch.tensor(v,device='cuda') for n,v in json.loads((WEIGHTS/f'center_{seed}.json').read_text()).items()}
    rows_out=[]
    for role in ('fit','dev'):
        rows=dataset(role)
        for j in range(0,len(rows),6):
            part=rows[j:j+6]; x=array(part,'x'); y=array(part,'y')
            mu=x.mean(2,keepdim=True); u=unit(x).flatten(); histories={k:x for k in ks}; last_y=x[:,:,-1]
            for t in range(0,1200,20):
                bs=net(torch.cat(list(histories.values()))).split(len(x))
                target=y[:,:,t:t+20]
                for (name,h),b in zip(list(histories.items()),bs):
                    v=issue(b,mu,ks[name],t)
                    err=v-target; avg=err.mean(2,keepdim=True)
                    met=torch.stack([err.square().mean((1,2,3,4)),avg.square().mean((1,2,3,4)),(err-avg).square().mean((1,2,3,4)),u],1).cpu().numpy()
                    rows_out.extend(dict(role=role,file=r['file'],re=r['re'],start=r['start'],arm=name,first=t+1,
                                         mse=m[0],mean_error=m[1],fluct_error=m[2],unit=m[3]) for r,m in zip(part,met))
                    histories[name]=v
    pd.DataFrame(rows_out).to_csv(OUT/f'center_windows_{seed}.csv.gz',index=False)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--seeds',nargs='+',type=int,default=[7,42,109])
    for seed in ap.parse_args().seeds:
        train(seed);evaluate(seed)
