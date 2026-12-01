"""Use the last reliable neural predictions to forecast the remaining reference error in a source POD basis."""
import argparse
import numpy as np
import torch
from reliability.backbone import configure
from conditional_rollout.memory import flatten,unflatten
from .data import CACHE,OUT,WEIGHTS,SEEDS,cases,read,save
from .references import Native,Reference
from .forks import source,weights
import json
MODES=('observed','unordered','ordered')
RIDGE=(.1,1.,10.)
WIDTH=16

def temporal(x):
    return torch.linspace(-1,1,20,device=x.device)/torch.linspace(-1,1,20,device=x.device).square().mean().sqrt()

def projected(v,ctx,U):
    return flatten(v)@U/(64*ctx['unit'][:,None,None])

def features(x,ctx,U,sequence):
    prefix=projected(x,ctx,U)
    q=temporal(x)[None,:,None]
    mean=prefix.mean(1)
    trend=(prefix*q).mean(1)
    aux=torch.stack([ctx[k] for k in ('misfit','spread','rate','dist','support')],1)
    R=ctx['R'];r0=projected(R[:,:,:20],ctx,U)
    rf=projected(R[:,:,20*(len(sequence)-1):20*len(sequence)],ctx,U)
    observed=torch.cat([aux,mean,trend,r0.mean(1)-mean,rf.mean(1)-r0.mean(1)],1)
    residual=torch.stack(sequence,dim=1)
    end=residual[:,-1]
    # Invariant comparator retains last-block spread and mean, and earlier spreads and means.
    block=end.mean(1)
    pooled=residual.mean((1,2))
    w1=end.std(1,unbiased=False)
    w2=residual.flatten(1,2).std(1,unbiased=False)
    s1=(end*q).mean(1)
    if len(sequence)==1:s2=s1
    else:
        time=torch.linspace(-1,1,len(sequence),device=x.device)
        s2=(residual.mean(2)*time[None,:,None]).mean(1)
    return dict(observed=observed,unordered=torch.cat([observed,block,pooled,w1,w2],1),
                ordered=torch.cat([observed,block,pooled,s1,s2],1))

def schedule(domain):
    cfg=json.loads((WEIGHTS/f'{domain}_handoff.json').read_text())
    return cfg['smooth']

@torch.inference_mode()
def collect(kind,role,seed):
    from .rollout import transition
    tag=kind
    independent=kind.endswith('_open')
    kind=kind.split('_')[0]
    if kind in ('airfoil','dipred'):
        rows,H,loader,domain=source(kind,role)
    else:
        domain=kind;H=1200;loader=read
        rows=cases(domain+'_'+role,'train' if role=='fit' else 'eval')
    native=Native(kind,seed);reference=Reference(domain)
    U=reference.library['basis'][:,:WIDTH].contiguous()
    plan=schedule(domain);cut=sum(plan)
    if not cut:raise ValueError('a preview needs a first call')
    chunks=[]
    for i in range(0,len(rows),8):
        part=rows[i:i+8];x=loader(part,0,20);y=loader(part,20,H);h=x
        names=[r['file'] for r in part] if role=='fit' and domain==kind else None
        ctx=reference.build(x,H,names);sc=native.scale(x);seq=[];ls=[]
        for j in range(cut):
            r=ctx['R'][:,:,20*j:20*j+20]
            b=native(h,sc)
            seq.append(projected(b-r,ctx,U))
            release=b+transition(j,plan)*(r-b)
            h=b if independent else release
            ls.append((release-y[:,:,20*j:20*j+20]).square().mean((1,2,3,4)))
        f=features(x,ctx,U,seq)
        e=y-ctx['R']
        coords=projected(e,ctx,U).reshape(len(x),H//20,20,WIDTH)
        q=temporal(x)[None,None,:,None]
        coeff=torch.cat([coords.mean(2),(coords*q).mean(2)],2)
        raw=e.square().mean((1,3,4)).reshape(len(x),H//20,20).mean(2)
        raw[:,:cut]=torch.stack(ls,1)
        f.update(y=coeff,loss=raw,unit=ctx['unit'])
        val={k:v.cpu().numpy() for k,v in f.items()}
        val.update(re=np.array([r['re'] for r in part]),files=np.array([r['file'] for r in part]),start=np.array([r['start'] for r in part]))
        chunks.append(val)
    data={k:np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    np.savez_compressed(CACHE/f'preview_{tag}_{role}_{seed}.npz',**data)
    return data

def fit(x,y,group,alpha):
    x=x.astype('f8');w=weights(group)
    mu=np.average(x,axis=0,weights=w);s=np.average((x-mu)**2,axis=0,weights=w)**.5
    s=s.clip(1.e-6)
    X=np.column_stack([np.ones(len(x)),((x-mu)/s).clip(-4,4)])
    gram=X.T@(w[:,None]*X)
    # Equal regularization for both matched descriptors; fit all leads in one solve.
    penalty=np.diag([.01]+[alpha]*(X.shape[1]-1))*len(x)
    beta=np.linalg.solve(gram+penalty,X.T@(y.reshape(len(x),-1)*w[:,None])).reshape(X.shape[1],*y.shape[1:])
    limit=np.quantile(np.abs(y),.95,axis=0).clip(.0001)
    return mu,s,beta,limit

def predict(x,mu,s,beta,limit):
    X=np.column_stack([np.ones(len(x)),((x-mu)/s).clip(-4,4)])
    return np.einsum('ni,itk->ntk',X,beta,optimize=True).clip(-limit,limit)

def train(kind,seed):
    domain=kind.split('_')[0] if kind.split('_')[0] in ('station','forced') else 'station'
    cut=sum(schedule(domain));data={}
    for role in ('fit','dev'):
        p=CACHE/f'preview_{kind}_{role}_{seed}.npz'
        data[role]=dict(np.load(p)) if p.exists() else collect(kind,role,seed)
    src,dev=data['fit'],data['dev'];stats=[];mout={};options={}
    for d in (src,dev):
        for mode in MODES:
            d['compact_'+mode]=np.column_stack([np.log(d['unit']),d[mode][:,5:]])
    all_modes=(*MODES,*('compact_'+k for k in MODES))
    for mode in all_modes:
        if mode in all_modes:
            for alpha in RIDGE:
                values=fit(src[mode],src['y'],src['re'],alpha)
                p=predict(dev[mode],*values)
                if mode.startswith('compact_'):
                    p[:,:,WIDTH:]=0.
                for shrink in (.25,.5,1.):
                    pred=shrink*p
                    delta=(pred*(pred-2*dev['y'])).sum(2)*dev['unit'][:,None]**2
                    delta[:,:cut]=0.
                    err=(dev['loss']+delta)*weights(dev['re'])[:,None]
                    objective=float(.5*(err[:,:10].mean()+err[:,8:10].mean()))
                    stats.append(dict(mode=mode,alpha=alpha,shrink=shrink,risk=objective,
                                      gain200=float(1-err[:,:10].mean()/np.average(dev['loss'][:,:10].mean(1),weights=weights(dev['re']))),
                                      gain_tail=float(1-err[:,8:10].mean()/np.average(dev['loss'][:,8:10].mean(1),weights=weights(dev['re'])))))
                options[(mode,alpha)]=values
        cfg=min([r for r in stats if r['mode']==mode],key=lambda r:r['risk']);mu,s,beta,lim=options[(mode,cfg['alpha'])]
        if mode.startswith('compact_'):
            beta=beta[:,:,:WIDTH];lim=lim[:,:WIDTH]
        for k,v in zip(('mu','std','coef','limit','shrink'),(mu,s,beta,lim,cfg['shrink'])):mout[mode+'_'+k]=np.asarray(v,dtype='f4')
    np.savez_compressed(WEIGHTS/f'preview_{kind}_{seed}.npz',**mout)
    save(OUT/f'preview_dev_{kind}_{seed}.json',stats)
    print('preview',kind,seed,[(m,round(100*min([r for r in stats if r['mode']==m],key=lambda r:r['risk'])['gain200'],2)) for m in all_modes],flush=True)

def deploy(feature,model,mode,j,U,ctx):
    get=lambda k:model[mode+'_'+k]
    f=((feature-get('mu'))/get('std')).clamp(-4,4)
    xx=torch.cat([f.new_ones((len(f),1)),f],1)
    # On transfer beyond a 400-frame own source, the evidence ends there; taper within four windows.
    idx=min(j,get('coef').shape[1]-1)
    decay=max(0.,1-(j-idx)/4)
    limit=get('limit')[idx]
    coef=torch.minimum(torch.maximum(xx@get('coef')[:,idx],-limit),limit)*get('shrink')*decay
    if coef.shape[1]==WIDTH:
        vec=coef[:,None].expand(-1,20,-1)
    else:
        a,b=coef.chunk(2,1)
        vec=a[:,None]+temporal(f)[None,:,None]*b[:,None]
    return unflatten((vec@U.T)*(ctx['unit'][:,None,None]*64))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('kind');p.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    a=p.parse_args();configure()
    for seed in a.seeds:train(a.kind,seed)
