"""Cross-fit the incremental value of keeping a signed block-mean forecast after neural calls stop."""
import json
import sys
import numpy as np
import torch
from .data import CACHE,WEIGHTS,OUT,SEEDS,save
from .preview import WIDTH,fit,predict,schedule
from .policy import ridge
from .forks import weights
from conditional_rollout.policy import stage

def descriptors(x,coef):
    # x consists of log speed, observed / reference fields and four neural innovation projections.
    start=x.shape[1]-4*WIDTH
    parts=[np.log1p(np.sqrt((x[:,start+i*WIDTH:start+(i+1)*WIDTH]**2).mean(1))*100) for i in (0,2,3)]
    change=np.log1p(np.sqrt((coef**2).mean(2))*100)
    return np.stack([np.broadcast_to(a[:,None],change.shape) for a in [x[:,0],*parts]]+[change],axis=2)

def features_torch(x,c):
    start=x.shape[1]-4*WIDTH
    terms=[x[:,0]]
    for i in (0,2,3):terms.append(torch.log1p(x[:,start+i*WIDTH:start+(i+1)*WIDTH].square().mean(1).sqrt()*100))
    terms.append(torch.log1p(c.square().mean(1).sqrt()*100))
    return torch.stack(terms,1)

def compute(m,x):
    X=np.column_stack([np.ones(len(x)),((x-m['mu'])/m['std']).clip(-4,4)])
    return (X@np.array(m['coef'])).ravel().clip(0,1.5)

def train(domain,seed):
    train=np.load(CACHE/f'preview_{domain}_fit_{seed}.npz');dev=np.load(CACHE/f'preview_{domain}_dev_{seed}.npz')
    path=WEIGHTS/f'preview_{domain}_{seed}.npz';base=np.load(path)
    cfg=min((r for r in json.loads((OUT/f'preview_dev_{domain}_{seed}.json').read_text()) if r['mode']=='compact_ordered'),key=lambda r:r['risk'])
    def x(d):
        return np.column_stack([np.log(d['unit']),d['ordered'][:,5:]])
    xtr=x(train);xd=x(dev);y=train['y'][:,:,:WIDTH];yd=dev['y'][:,:,:WIDTH]
    src=np.zeros_like(y)
    for group in np.array_split(np.unique(train['re']),min(5,len(np.unique(train['re'])))):
        held=np.isin(train['re'],group)
        src[held]=cfg['shrink']*predict(xtr[held],*fit(xtr[~held],y[~held],train['re'][~held],cfg['alpha']))
    d=cfg['shrink']*predict(xd,*[base['compact_ordered_'+k] for k in ('mu','std','coef','limit')])
    groups=np.array([stage(20*j) for j in range(y.shape[1])])
    cut=sum(schedule(domain))
    f=descriptors(xtr,src);df=descriptors(xd,d)
    g=(src*src).sum(2);c=(src*y).sum(2)
    models={};reports=[]
    for kind in ('fixed','lead','state'):
        scores=[];configs=[]
        for penalty in (.05,.5,5.):
            mult=np.ones(d.shape[:2]);m=[]
            for s in range(5):
                times=(np.arange(len(groups))>=cut)
                if kind!='fixed':
                    times=times&(groups==max(s,groups[cut]))
                if not any(times):times=(np.arange(len(groups))==cut)
                vals=f[:,times,:] if kind=='state' else f[:,times,:0]
                flat=vals.reshape(len(f)*times.sum(),vals.shape[-1])
                att=np.repeat(weights(train['re']),times.sum())
                model=ridge(flat,(g[:,times].flatten()*att)[:,None,None],(c[:,times].flatten()*att)[:,None],penalty)
                m.append(model)
                ix=groups==s
                if ix.any():
                    v=df[:,ix,:] if kind=='state' else df[:,ix,:0]
                    mult[:,ix]=compute(model,v.reshape(len(v)*ix.sum(),v.shape[-1])).reshape(len(v),-1)
            p=mult[:,:,None]*d
            delta=(p*(p-2*yd)).sum(2)*dev['unit'][:,None]**2
            delta[:,:cut]=0.
            error=(dev['loss']+delta)*weights(dev['re'])[:,None]
            crit=float((error[:,:10].mean()+error[:,8:10].mean())/2)
            scores.append(crit);configs.append(m);reports.append(dict(rule=kind,alpha=penalty,risk=crit,early=float(error[:,:10].mean()),tail=float(error[:,8:10].mean())))
        models[kind]=configs[np.argmin(scores)]
    save(WEIGHTS/f'release_value_{domain}_{seed}.json',models)
    save(OUT/f'release_value_dev_{domain}_{seed}.json',reports)
    # Keep continuous predicted gains and actual branch outcomes on the source outer folds.
    np.savez_compressed(OUT/f'preview_oof_{domain}_{seed}.npz',files=train['files'],re=train['re'],start=train['start'],
                        increment=(g-2*c)*train['unit'][:,None]**2,observable=f)
if __name__=='__main__':
    for s in SEEDS:train(sys.argv[1],s)
