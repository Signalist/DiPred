"""Source-only pilot for one irreversible decision on the number of paid neural calls."""
import sys
import json
import numpy as np
import pandas as pd
import torch
from reliability.backbone import configure
from .data import OUT,CACHE,SEEDS,cases,read,save
from .references import Native,Reference
from .policy import risk_features
from .rollout import transition
from .forks import weights
FEATURES=('level_disagreement','motion_disagreement','signed_radius','signed_angle','boundary_jump','rate','spread','prefix_misfit','neighbor_distance','support','signed_early_motion','outlet_inlet')
# All policies share one original neural prefix window. The cheapest and most expensive
# alternatives are the same in every conditional comparison for a given source family.
PLANS={'station':[(1,2),(1,4),(2,5),(4,6),(4,12)],'forced':[(2,2),(4,4),(4,8),(4,12),(4,16)]}
def covariates(x,b,ctx):
    r=ctx['R'][:,:,:20]
    z=risk_features(ctx,x,b,r,0)
    from .policy import proj,polar
    mid=proj(r,ctx).mean(1,keepdim=True)
    delta=proj(b,ctx)-proj(r,ctx)
    _,angle=polar(mid,delta[:,-5:].mean(1,keepdim=True)-delta[:,:5].mean(1,keepdim=True))
    speed=(x[:,0,:,:,-4:].mean((1,2,3))-x[:,0,:,:,:4].mean((1,2,3)))/ctx['unit']
    return torch.cat((z,angle[:,None],speed[:,None]),1)

@torch.inference_mode()
def collect(domain,role,seed):
    plans=PLANS[domain];H=400;rows=cases(domain+'_'+role,'train' if role=='fit' else 'eval')
    ref=Reference(domain);net=Native(domain,seed);batches=[]
    for i in range(0,len(rows),8):
        part=rows[i:i+8];x=read(part,0,20);y=read(part,20,H)
        ctx=ref.build(x,H,[r['file'] for r in part] if role=='fit' else None)
        sc=net.scale(x);state=[x]*len(plans);ind=x
        closed=[];opened=[]
        for j in range(H//20):
            r=ctx['R'][:,:,20*j:20*j+20];target=y[:,:,20*j:20*j+20]
            ib=net(ind,sc)
            if j==0:X=covariates(x,ib,ctx)
            live=[k for k,plan in enumerate(plans) if transition(j,plan)<1]
            calc={}
            if j==0:calc={k:ib for k in live}
            elif live:
                bb=net(torch.cat([state[k] for k in live]),sc.repeat(len(live),1,1,1,1))
                calc=dict(zip(live,bb.split(len(x))))
            cl=[];op=[]
            for k,plan in enumerate(plans):
                g=transition(j,plan)
                if g<1:
                    b=calc[k];v=b+g*(r-b);o=ib+g*(r-ib)
                else:v=o=r
                state[k]=v
                cl.append((v-target).square().mean((1,2,3,4)))
                op.append((o-target).square().mean((1,2,3,4)))
            closed.append(torch.stack(cl,1));opened.append(torch.stack(op,1));ind=ib
        batches.append(dict(x=X.cpu().numpy(),closed=torch.stack(closed,2).cpu().numpy(),opened=torch.stack(opened,2).cpu().numpy(),
                            unit=ctx['unit'].cpu().numpy(),files=[r['file'] for r in part],re=[r['re'] for r in part],start=[r['start'] for r in part]))
    return {k:np.concatenate([a[k] for a in batches]) for k in batches[0]}

def risk(a):
    return .5*(a[:,:,:10].mean(2)+a[:,:,8:10].mean(2))

def learn(x,y,re):
    """One deterministic threshold, selected by trajectory-balanced benefit on source."""
    w=weights(re)
    best=(float('-inf'),None)
    for j,name in enumerate(FEATURES):
        for q in (.25,.5,.75):
            cut=np.quantile(x[:,j],q)
            for sign in (-1,1):
                take=sign*(x[:,j]-cut)>0
                if not .15<=np.average(take,weights=w)<=.85:continue
                # Surplus over an uninformed assignment at the identical average call count.
                p=np.average(take,weights=w)
                gain=np.average((take-p)*y,weights=w)
                if gain>best[0]:best=gain,dict(j=j,name=name,cut=float(cut),sign=sign)
    if best[1] is None:return dict(j=0,name='constant',cut=1e30,sign=1)
    return best[1]
def choose(x,m):
    return int(m['sign'])*(x[:,m['j']]-m['cut'])>0

def assess(d,short,long,decide):
    w=weights(d['re']);allcost=risk(d['closed'])
    a=allcost[:,short];b=allcost[:,long]
    take=np.asarray(decide);p=np.average(take,weights=w)
    v=np.where(take,b,a);random=(1-p)*a+p*b
    return dict(p_long=float(p),mse=float(np.average(v,weights=w)),random=float(np.average(random,weights=w)),
                short=float(np.average(a,weights=w)),long=float(np.average(b,weights=w)),
                gain_equal_cost=float(100*(1-np.average(v,weights=w)/np.average(random,weights=w))),
                oracle=float(np.average(np.minimum(a,b),weights=w)))

def train(domain,seed):
    data={}
    for role in ('fit','dev'):
        path=CACHE/f'stopping_{domain}_{role}_{seed}.npz'
        if not path.exists():np.savez_compressed(path,**collect(domain,role,seed))
        data[role]=dict(np.load(path))
    tr,dev=data['fit'],data['dev'];plans=PLANS[domain];short,long=0,len(plans)-1
    # Normalization is an initialization statistic. Decisions cannot observe outcome risk.
    y=(risk(tr['closed'])[:,short]-risk(tr['closed'])[:,long])/tr['unit']**2
    dec=np.zeros(len(y),bool)
    for hold in np.array_split(np.unique(tr['re']),min(5,len(np.unique(tr['re'])))):
        use=np.isin(tr['re'],hold)
        m=learn(tr['x'][~use],y[~use],tr['re'][~use]);dec[use]=choose(tr['x'][use],m)
    model=learn(tr['x'],y,tr['re']);ch=choose(dev['x'],model)
    small=sum(plans[short]);big=sum(plans[long])
    scores={}
    for role,d,choices in [('source_crossfit',tr,dec),('dev',dev,ch)]:
        result=assess(d,short,long,choices);calls=small+result['p_long']*(big-small)
        cost=risk(d['closed'])
        point=[float(np.average(v,weights=weights(d['re']))) for v in cost.T]
        rng=range(len(plans));pure=min((i for i in rng if sum(plans[i])<=calls+1e-10),key=lambda i:point[i])
        result.update(calls=calls,affordable_fixed=point[pure],fixed_plan=plans[pure],gain_affordable_fixed=100*(1-result['mse']/point[pure]))
        # The convex hull of all constant schedules gives a randomized equal-compute comparator.
        hull=min(((1-(calls-sum(plans[i]))/(sum(plans[j])-sum(plans[i])))*point[i]+
                 (calls-sum(plans[i]))/(sum(plans[j])-sum(plans[i]))*point[j])
                 for i in rng for j in rng if sum(plans[i])<sum(plans[j]) and sum(plans[i])-1e-9<=calls<=sum(plans[j])+1e-9)
        result.update(equal_cost_hull=hull,gain_over_hull=100*(1-result['mse']/hull))
        scores[role]=result
    # Source-only fixed open and closed optima on this same five-schedule grid.
    openrisk=risk(dev['opened']);close=risk(dev['closed']);w=weights(dev['re'])
    scores['best_open']=plans[np.argmin(np.average(openrisk,axis=0,weights=w))]
    scores['best_closed']=plans[np.argmin(np.average(close,axis=0,weights=w))]
    save(OUT/f'stopping_{domain}_{seed}.json',dict(model=model,short=plans[short],long=plans[long],scores=scores))
    print(domain,seed,model['name'],[(r,round(scores[r]['gain_over_hull'],2)) for r in ('source_crossfit','dev')],flush=True)
if __name__=='__main__':
    configure()
    for s in SEEDS:train(sys.argv[1],s)
