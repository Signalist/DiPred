"""Train on causal per-block moments. Each readout uses the same spatial averaging."""
import sys
from .common import *
from .estimator import Estimator,stats,update_rule
from research.transfer180.online import objective,sample_weights

def identity(seed,stage):
    return dict(parent_patch=load(PARENT/'results/baseline/B/patch'/str(seed)/'fit.json')['weight'],
        b3=load(ROOT/'research/protocol180/results/outer-lock.json')['B']['arms']['B3-spatial-online']['checkpoints'][str(seed)],
        feature=digest(ROOT/'research/transfer180/online.py'),moments=digest(HERE/'bfit.py'),
        basis=digest(HERE/'estimator.py'),native=source_hash(),episodes=[x['initial'] for x in rows(stage)])

@torch.no_grad()
def bank(seed,stage):
    assert stage in ('train','inner','dev')
    path=CACHE/'moments'/str(seed)/(stage+'.pt');meta=identity(seed,stage)
    if path.exists():
        assert load(path.with_suffix('.json'))==dict(identity=meta,sha=digest(path))
        return {k:v.cuda() for k,v in torch.load(path).items()}
    setup(seed);native=Native();net=Estimator(seed);old=parent_model('B','B3-spatial-online',seed)
    rec=[]
    for row in rows(stage):
        o=observe(row);h=a=o.h;state=torch.zeros_like(h);past=[];episode=[];old.reset()
        for k in range(9):
            b=native(h);p,x=net.fields(h,b,a,state,k);p3=b+old.delta(h,b,a,state,k)
            basis=torch.cat([x,torch.tanh(x)],-2)
            # Both parent forecasts and features are materialized before this block is revealed.
            y=o.label(k);g,q,v=stats(basis,(y-p)/UNIT);_,q3,v3=stats(x,(y-p3)/UNIT)
            episode.append([g,q,v,q3,v3])
            r=y-b;past.extend([b,r]);state=torch.cat([r]+past,2);h=y
        rec.append([torch.stack(v,1) for v in zip(*episode)])
    data=dict(zip(['g','q','v','q3','v3'],[torch.cat(v) for v in zip(*rec)]))
    path.parent.mkdir(exist_ok=True,parents=True);torch.save({k:v.cpu() for k,v in data.items()},path)
    save(path.with_suffix('.json'),dict(identity=meta,sha=digest(path)))
    return data

def calibrate(seed,parent,shared):
    z=bank(seed,'train');g=z['g'][...,:6,:6];q=z['q3'] if parent=='B3' else z['q'][...,:6]
    w=sample_weights('train')
    G=(g*w[:,None,None,None,None,None]).mean((0,1));Q=(q*w[:,None,None,None,None]).mean((0,1))
    priorG=g.mean((0,1))
    if shared:G=G.mean(1,keepdim=True);Q=Q.mean(1,keepdim=True);priorG=priorG.mean(1,keepdim=True)
    ridge=.015*G.diagonal(dim1=-2,dim2=-1).mean().clamp_min(1e-5)*torch.eye(6,device='cuda')
    base=torch.linalg.solve(G+ridge,Q.unsqueeze(-1)).squeeze(-1)
    return dict(base=base,prior=.30*priorG+ridge)

def adapt_prior(prior,a):
    d=torch.exp(1.2*a.tanh())
    return d.unsqueeze(-1)*prior*d.unsqueeze(-2)

def train(seed,name,feature,loss_name):
    setup(seed);folder=parameters('B',name,seed);folder.mkdir(exist_ok=True,parents=True)
    start=tick();torch.cuda.reset_peak_memory_stats();orig=Estimator(seed)
    data={s:bank(seed,s) for s in ('train','inner')};weight={s:sample_weights(s) for s in data}
    value=torch.nn.Parameter(torch.zeros((2,1,6,6) if feature=='basis' else (2,1,6),device='cuda'))
    opt=torch.optim.Adam([value],lr=.009)
    def current():
        return {'mapping':.5*value.tanh()} if feature=='basis' else {'prior':adapt_prior(orig.prior,value)}
    def loss(stage,ix,target):
        pars=current();d=data[stage];g,q,v=[d[k][ix] for k in ('g','q','v')]
        if feature=='basis':
            eye=torch.eye(6,device='cuda').expand_as(value)
            t=torch.cat([eye,pars['mapping']],-1);g=t@g@t.transpose(-1,-2);q=(t@q.unsqueeze(-1)).squeeze(-1)
        else:g=g[...,:6,:6];q=q[...,:6]
        theta=orig.base;hist=[];errs=[];prior=pars.get('prior',orig.prior)
        if target=='score':errs.append(objective(g[:,0],q[:,0],v[:,0],theta))
        for k in range(8):
            hist.append((g[:,k],q[:,k]))
            if loss_name!='direct':theta=update_rule('cum',hist,orig.base,theta,prior)
            j=k if target=='support' else k+1
            errs.append(objective(g[:,j],q[:,j],v[:,j],theta))
        return (torch.stack(errs,1)*weight[stage][ix,None,None,None]).mean()
    curve=[];best=float('inf')
    for ep in range(41):
        if ep:
            for ix in torch.randperm(len(weight['train']),device='cuda').split(9):
                opt.zero_grad(set_to_none=True);l=loss('train',ix,'support' if loss_name=='support' else 'next')
                l.backward();torch.nn.utils.clip_grad_norm_([value],2.);opt.step()
        if ep%4==0:
            with torch.no_grad():
                a=loss('inner',slice(None),'score').item();curve.append(dict(epoch=ep,inner=a))
                if a<best:
                    best=a;torch.save({k:v.detach().cpu() for k,v in current().items()},folder/'model.pt')
    save(folder/'fit.json',dict(curve=curve,weight=digest(folder/'model.pt'),seed=seed,params=value.numel(),
         **cost(start,updates=160,query_exposures=40*36*8,feature=feature,objective=loss_name)))
