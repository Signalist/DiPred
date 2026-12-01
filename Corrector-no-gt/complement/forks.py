"""Matched decision interventions and source-only learning of incremental closed-loop loss."""
import argparse
import json
import time
import numpy as np
import pandas as pd
import torch
from reliability.backbone import configure
from conditional_rollout.policy import stage
from .data import CACHE,OUT,WEIGHTS,SEEDS,read,records,save
from .references import Native,Reference
from .policy import expand,risk_features,legacy_weight,old_weights,ridge,coefficients

ANCHORS=(0,20,40,80,120,160,240,300,380,760,1100)
ACTIONS=('off','half','current','takeover')
CHANCES=(20,100)

def source(kind,role):
    if kind in ('airfoil','dipred'):
        from flow import records as naca
        rows=naca('train' if role=='fit' else 'development')
        span=400
        return [dict(row,start=s) for row in rows for s in sorted({0,row['frames']-420})],span,naca_read,'station'
    rows=records(kind+'_'+role)
    origins=(0,1100,2200) if role=='fit' else (0,2770)
    return [dict(row,start=s) for row in rows for s in origins],1200,read,kind

def naca_read(rows,offset,count):
    """Cache the same source windows for all three Fourier seeds and the original DiPred."""
    from flow import fields
    import uuid
    target=CACHE/'naca_source';target.mkdir(parents=True,exist_ok=True)
    chunks=[]
    for row in rows:
        p=target/(row['file']+'_'+str(row['start'])+'.npy')
        if not p.exists():
            a=fields([row],0,420)[0].cpu().numpy()
            temp=p.with_name(p.stem+'_'+uuid.uuid4().hex+'.tmp.npy')
            np.save(temp,a);temp.replace(p)
        chunks.append(np.load(p,mmap_mode='r')[:,offset:offset+count])
    return torch.from_numpy(np.stack(chunks)).cuda()

def default_gain(kind,ctx,b,r,t,k):
    if kind=='forced':
        return torch.full_like(ctx['unit'],min(.85,(t/20+.5)/8))
    return legacy_weight(ctx,b,r,t,k)

def move(b,r,g):
    return b+expand(g)*(r-b)

def direct_stat(b,r,y,f,u):
    delta=r-b
    denom=u.square()
    return torch.stack((delta.square().mean((1,2,3,4))/denom,
                        (delta*(y-b)).mean((1,2,3,4))/denom),1)

def feats(x):
    # Match the capacity of the published scalar gate while allowing calibration on its own backbone.
    return x[:,[0,1,6,7]]

@torch.inference_mode()
def collect(kind,role,seed,target=None,reference_domain=None):
    if target:
        from .seal import verify
        from .data import cases
        verify()
        rows,H,load,domain=cases(target),1200,read,reference_domain or kind
    else:rows,H,load,domain=source(kind,role)
    net=Native(kind,seed);reference=Reference(domain);k=old_weights(seed)
    samples=[];open_rows=[];closed_rows=[];start=time.monotonic()
    for j in range(0,len(rows),6):
        part=rows[j:j+6];x=load(part,0,20);y=load(part,20,H)
        names=[r['file'] for r in part] if role=='fit' and kind in ('station','forced') else None
        ctx=reference.build(x,H,names);sc=net.scale(x)
        h=x;ind=x
        for t in range(0,H,20):
            r=ctx['R'][:,:,t:t+20];truth=y[:,:,t:t+20]
            if t:
                pred=net(torch.cat([h,ind]),sc.repeat(2,1,1,1,1))
                b,ind_b=pred.chunk(2)
            else:b=ind_b=net(x,sc)
            z=risk_features(ctx,h,b,r,t);iz=risk_features(ctx,ind,ind_b,r,t)
            g=default_gain(domain,ctx,b,r,t,k)
            for container,values,bb in ((open_rows,iz,ind_b),(closed_rows,z,b)):
                st=direct_stat(bb,r,truth,values,ctx['unit'])
                tensor=torch.cat((feats(values),st),1).cpu().numpy()
                container.extend((p['re'],t,*row) for p,row in zip(part,tensor))
            if t in ANCHORS and t+100<=H:
                acts=torch.stack([torch.zeros_like(g),torch.full_like(g,.5),g,torch.ones_like(g)])
                path=b[None]+acts[:,:,None,None,None,None]*(r-b)[None]
                immediate=(path-truth[None]).square().mean((2,3,4,5))
                total=immediate.clone()
                for s in range(t+20,t+100,20):
                    bb=net(path.flatten(0,1).contiguous(),sc.repeat(4,1,1,1,1))
                    rr=ctx['R'][:,:,s:s+20]
                    future=rr.repeat(4,1,1,1,1)
                    if domain=='forced':
                        gg=torch.full_like(bb[:,0,0,0,0],min(.85,(s/20+.5)/8))
                    else:
                        repeated={name:ctx[name].repeat(4) for name in ('unit','misfit','spread','support')}
                        gg=legacy_weight(repeated,bb,future,s,k)
                    path=move(bb,future,gg).reshape(4,len(x),*x.shape[1:])
                    total+=(path-y[None,:,:,s:s+20]).square().mean((2,3,4,5))
                res=torch.cat([z,g[:,None],ctx['unit'][:,None],immediate.T,total.T/5],1).cpu().numpy()
                samples.extend((p['file'],p['re'],p['start'],t,*row) for p,row in zip(part,res))
            ind=ind_b;h=move(b,r,g)
    cols=['file','re','start','t']+['x'+str(i) for i in range(10)]+['g','unit']+[f'e{h}_{a}' for h in CHANCES for a in ACTIONS]
    table=pd.DataFrame(samples,columns=cols)
    if not np.isfinite(table.select_dtypes('number')).all().all():raise ValueError('nonfinite fork measurements')
    table.to_csv(OUT/f'fork_{kind}_{target or role}_{seed}.csv.gz',index=False)
    if role=='fit':
        np.savez_compressed(CACHE/f'mixture_{kind}_{seed}.npz',open=np.array(open_rows),closed=np.array(closed_rows))
    print(kind,role,seed,'forks',len(table),round(time.monotonic()-start,1),flush=True)
    return table

def weights(re):
    _,ix,n=np.unique(re,return_counts=True,return_inverse=True)
    return 1/n[ix]/len(n)*len(ix)

def fit_scalar(a,mode):
    groups=np.array([stage(t) for t in a[:,1]])
    models=[]
    for s in range(5):
        ids=np.ones(len(a),bool) if mode=='fixed' else groups==min(s,groups.max())
        v=a[ids];w=weights(v[:,0])
        f=v[:,2:6] if mode=='state' else v[:,2:2]
        models.append(ridge(f,v[:,-2,None,None]*w[:,None,None],v[:,-1,None]*w[:,None],.03))
    return models

def scalar(m,z,t):
    pred=m[stage(t)]
    f=feats(z) if len(pred['mu']) else z[:,:0]
    return coefficients(f,pred)[:,0].clamp(-.5,1.25)

def design(df,which):
    z=df[[f'x{i}' for i in range(10)]].to_numpy(dtype='f8')
    return z if which=='state' else z[:,:0]

def value_fit(df,which,horizon):
    u=df.unit.to_numpy()[:,None]
    err=df[[f'e{horizon}_{a}' for a in ACTIONS]].to_numpy()
    y=(err-err[:,:1])/(u*u)
    x=design(df,which)
    stages=np.array([stage(t) for t in df.t])
    models=[]
    for s in range(5):
        use=stages==min(s,stages.max());v=x[use];w=weights(df.re.to_numpy()[use]);mu=v.mean(0);std=v.std(0).clip(1.e-5)
        X=np.column_stack((np.ones(len(v)),((v-mu)/std).clip(-4,4)))
        beta=np.linalg.solve(X.T@(w[:,None]*X)+np.diag([.002]+[.35]*(X.shape[1]-1))*len(v),X.T@(w[:,None]*y[use]))
        models.append(dict(mu=mu.tolist(),std=std.tolist(),coef=beta.tolist()))
    return models

def score(df,models,which,horizon):
    xx=design(df,which)
    stages=np.array([stage(t) for t in df.t]);choice=np.empty(len(df),int)
    for s,m in enumerate(models):
        ix=stages==s;v=xx[ix];x=np.column_stack((np.ones(len(v)),((v-m['mu'])/m['std']).clip(-4,4)))
        choice[ix]=(x@np.array(m['coef'])).argmin(1)
    return choice

def decisions(df,choices,h):
    err=df[[f'e{h}_{a}' for a in ACTIONS]].to_numpy()
    i=np.arange(len(err));cost=err[i,choices];oracle=err.min(1);off=err[:,0]
    res=df[['file','re','start','t','unit']].copy()
    res['action']=choices;res['cost']=cost;res['off']=off;res['regret']=cost-oracle
    # A current-policy action with a zero coefficient is also a refusal.
    on=(choices!=0)&((choices!=2)|(df.g.to_numpy()!=0))
    tol=np.finfo('f8').eps
    res['accepted']=on.astype(int);res['false_accept']=(on&(cost>off+tol)).astype(int)
    res['false_refuse']=(~on&(oracle<off-tol)).astype(int);res['better_available']=(oracle<off-tol).astype(int)
    return res

def train(kind,seed):
    def get(role):
        path=OUT/f'fork_{kind}_{role}_{seed}.csv.gz'
        return pd.read_csv(path) if path.exists() else collect(kind,role,seed)
    df=get('fit');dev=get('dev')
    models={};all_rows=[]
    for h in CHANCES:
        for which in ('lead','state'):
            m=value_fit(df,which,h);models[f'{which}{h}']=m
            splits=np.array_split(np.array(sorted(df.re.unique())),min(5,df.re.nunique()))
            pieces=[]
            for held in splits:
                test=df.re.isin(held);obs=df.loc[test]
                sel=score(obs,value_fit(df.loc[~test],which,h),which,h)
                pieces.append(decisions(obs,sel,h))
            all_rows+=[pd.concat(pieces).assign(split='source_crossfit',rule=which,horizon=h),
                      decisions(dev,score(dev,m,which,h),h).assign(split='development',rule=which,horizon=h)]
        for tag,obs in (('source_crossfit',df),('development',dev)):
            err=obs[[f'e{h}_{a}' for a in ACTIONS]].to_numpy()
            for nm,action in [('off',np.zeros(len(obs),int)),('current',np.full(len(obs),2)),('support',np.where(obs.x9>=.5,3,0)),('oracle',err.argmin(1))]:
                all_rows.append(decisions(obs,action,h).assign(split=tag,rule=nm,horizon=h))
    data=np.load(CACHE/f'mixture_{kind}_{seed}.npz')
    models.update({f'closed_{v}':fit_scalar(data['closed'],v) for v in ('fixed','lead','state')})
    models['independent']=fit_scalar(data['open'],'state')
    pd.concat(all_rows).to_csv(OUT/f'fork_decisions_{kind}_{seed}.csv.gz',index=False)
    save(WEIGHTS/f'fork_{kind}_{seed}.json',models)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('kind',choices=['station','forced','airfoil','dipred']);p.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    a=p.parse_args();configure()
    for seed in a.seeds:train(a.kind,seed)
