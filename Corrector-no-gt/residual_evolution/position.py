"""Seed-matched location estimates, direction-preserving controls, and scalar calibration."""
import argparse
import json
import pandas as pd
import torch
from correct import stage
from flow import Native, fields
from spatial_subspace.common import batches, issue, Background
from spatial_subspace.patches import decompose, K, field, patches, overlap
from spatial_subspace.projection import fitfile, signals, training, truthspace
from .core import OUT, WEIGHTS, head


class Location:
    def __init__(self,seed):
        path=fitfile('location') if seed==42 else WEIGHTS/f'location_{seed}.pt'
        self.fit={s:{k:v.cuda() for k,v in x.items()} for (s,obj),x in torch.load(path).items() if obj=='remaining'}
        self.prior={s:decompose(x['prior'])[1][...,-K:] for s,x in self.fit.items()}

    def basis(self,x,h,b,t,mu,c,a,mode,features=None):
        if mode=='prior':
            return self.prior[stage(t)].expand(len(x),-1,-1,-1)
        f=signals(x,h,b,c,a,mu,'location') if features is None else features
        model=self.fit[stage(t)]
        mat=f@model['w']+model['bias']
        if mode=='shared':
            mat=mat.mean(1,keepdim=True)
        return decompose(mat)[1][...,-K:].expand(-1,20,-1,-1)


def scale_for(q, delta, norm_only):
    p=patches(delta)
    projected=field((p@q)@q.transpose(-1,-2))
    if norm_only:
        axes=(1,3,4)
        ratio=projected.square().sum(axes,keepdim=True)/delta.square().sum(axes,keepdim=True).clamp_min(1e-20)
        return delta*ratio.sqrt()
    return projected


class Policy:
    def __init__(self,name,seed):
        self.name=name
        self.net=head('A',seed)
        self.loc=Location(seed) if name.split('_')[0] in ('frame','prior','shared') else None
        if name.split('_')[0] in ('scalar','stage','distill'):
            self.alpha=json.loads((WEIGHTS/f'scalar_{seed}.json').read_text())
            if name.startswith('distill'):
                self.scales=json.loads((WEIGHTS/f'distill_{seed}.json').read_text())
    def __call__(self,x,h,b,t,mu,c):
        a=self.net(x,h,b,t,mu,c)
        mode=self.name.split('_')[0]
        if mode=='scalar':
            d=(a-c)*self.alpha['rollout']
        elif mode=='stage':
            d=(a-c)*self.alpha['stage_ls'][stage(t)]
        elif mode=='flat':
            d=.5*(a-c)
        elif mode=='distill':
            d=self.scales[stage(t)]*(a-c)
        elif mode=='A':
            d=a-c
        else:
            q=self.loc.basis(x,h,b,t,mu,c,a,mode)
            d=scale_for(q,a-c,'norm' in self.name)
        if self.name.endswith('_lock'):
            d=d-d.mean(2,keepdim=True)
        return c+d


@torch.no_grad()
def fit(seed):
    net=head('A',seed)
    if seed!=42:
        training('location',net=net,target_objects={'remaining'}, output_path=WEIGHTS/f'location_{seed}.pt')
    native,bg=Native(),Background()
    scales=[0.,.25,.5,.75,1.]
    risks=torch.zeros(len(scales),dtype=torch.float64)
    products=torch.zeros(3,2,dtype=torch.float64)
    for rows,x in batches('train',[20,240],200):
        mu=bg.memory(x,[r['group'] for r in rows])
        y=fields(rows,20,200)
        for j,alpha in enumerate(scales):
            def action(x,h,b,t,m,c):
                return c+alpha*(net(x,h,b,t,m,c)-c)
            for t,h,b,c,adj in issue(native,bg,x,mu,200,action):
                residual=y[:,:,t:t+20]-b
                risks[j]+=(b+adj-y[:,:,t:t+20]).square().mean((1,2,3,4)).double().sum().cpu()
                if alpha in (0.,1.):
                    d=net(x,h,b,t,mu,c)-c
                    products[stage(t)]+=torch.stack([(d*(residual-c)).double().sum(),d.double().square().sum()]).cpu()
    stats=dict(candidates=scales,train_mse=(risks/(92*10)).tolist(),rollout=scales[risks.argmin().item()],
               stage_ls=(products[:,0]/products[:,1]).clamp(0,1).tolist())
    (WEIGHTS/f'scalar_{seed}.json').write_text(json.dumps(stats,indent=2)+'\n')


@torch.no_grad()
def diagnose(seed):
    native,bg,net,loc=Native(),Background(),head('A',seed),Location(seed)
    result=[]
    for rows,x in batches('development',[400,40],400):
        mu=bg.memory(x)
        releases=list(issue(native,bg,x,mu,400,net))
        y=fields(rows,20,400)
        for t,h,b,c,a in releases:
            if t not in (0,20,80,180,380):
                continue
            d=a-c
            e=y[:,:,t:t+20]-b-c
            _,q=truthspace(patches(e).transpose(-1,-2),'location')
            target=q@q.transpose(-1,-2)
            f=signals(x,h,b,c,a,mu,'location')
            def cos(u,v):
                u,v=u.flatten(1),v.flatten(1)
                den=u.norm(dim=1)*v.norm(dim=1)
                return torch.where(den>1e-10,(u*v).sum(1)/den.clamp_min(1e-20),torch.zeros_like(den))
            for name in ['oracle','frame','prior','shared']:
                u=q if name=='oracle' else loc.basis(x,h,b,t,mu,c,a,name,f)
                mat=u@u.transpose(-1,-2)
                projected=scale_for(u,d,False)
                scaled=scale_for(u,d,True)
                centered=lambda z:z-z.mean(1,keepdim=True)
                # Best signed amplitude on the original direction uses truth for diagnosis only.
                aa=(d*e).sum((1,3,4),keepdim=True)/d.square().sum((1,3,4),keepdim=True).clamp_min(1e-20)
                pos=mat.diagonal(dim1=-2,dim2=-1)
                truepos=target.diagonal(dim1=-2,dim2=-1)
                metrics=dict(overlap=overlap(u,q).mean(1),change_cos=cos(centered(mat),centered(target)),
                             diff_cos=cos(mat.diff(dim=1),target.diff(dim=1)),location_change=cos(centered(pos),centered(truepos)))
                for lab,out in [('unchanged',d),('direction',projected),('scale',scaled),('oracle_scale',aa*d)]:
                    metrics[lab]=(out-e).square().mean((1,2,3,4))
                values=torch.stack(list(metrics.values()),1).cpu().numpy()
                for row,v in zip(rows,values):
                    result.append(dict(file=row['file'],group=row['group'],start=row['start'],first=t+1,
                                       seed=seed,method=name,**dict(zip(metrics,v))))
    pd.DataFrame(result).to_csv(OUT/f'position_diagnostic_{seed}.csv',index=False)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',nargs='+',type=int,required=True)
    for seed in p.parse_args().seeds:
        fit(seed)
        diagnose(seed)
