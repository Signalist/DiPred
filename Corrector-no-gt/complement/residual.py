"""Estimate conditional temporal residuals with source-only sufficient statistics."""
import argparse
import numpy as np
import torch
from reliability.backbone import configure
from .data import CACHE, OUT, WEIGHTS, SEEDS, cases, read, save
from .references import Native, Reference
from .policy import candidate_fields, descriptors, second_moments, ridge
MODES=('prefix','mean','ordered')
# More resolution over the early transition where the neural forecast carries skill.
BOUND=(20,40,60,80,100,120,160,200,320,400,600,800,1000,1200)
ALPHAS=(.03,.3,3.)
def band(t):
    return int(np.searchsorted(BOUND,t,side='right'))

@torch.inference_mode()
def stats(domain,role,seed):
    torch.manual_seed(121)
    paths=cases(domain+'_'+role,'train' if role=='fit' else 'eval')
    native=Native(domain,seed)
    reference=Reference(domain)
    batches=[]
    for i in range(0,len(paths),8):
        rows=paths[i:i+8]
        x=read(rows,0,20)
        y=read(rows,20,1200)
        ref=reference.build(x,1200,[r['file'] for r in rows] if role=='fit' else None)
        b=native(x,native.scale(x))
        features,offset,slope=descriptors(x,ref,b)
        # All readouts share the ordered model's leading candidate columns.
        result={key:value.cpu().numpy() for key,value in features.items()}
        grams=[];products=[];loss=[]
        for t in range(0,1200,20):
            f=candidate_fields(ref,t,offset,slope,'ordered')
            target=y[:,:,t:t+20]-ref['R'][:,:,t:t+20]
            g,c=second_moments(f,target,ref['unit'])
            grams.append(g);products.append(c)
            loss.append(target.square().mean((1,2,3,4)))
        result.update(gram=torch.stack(grams,1).cpu().numpy(),target=torch.stack(products,1).cpu().numpy(),
                      loss=torch.stack(loss,1).cpu().numpy(),unit=ref['unit'].cpu().numpy(),re=np.array([r['re'] for r in rows]),
                      files=np.array([r['file'] for r in rows]),starts=np.array([r['start'] for r in rows]))
        batches.append(result)
    joined={k:np.concatenate([part[k] for part in batches]) for k in batches[0]}
    np.savez_compressed(CACHE/f'residual_{domain}_{role}_{seed}.npz',**joined)
    return joined

def estimate(train,dev):
    """L2 regularization by source development. Equal mean error per Re in both objectives."""
    def balance(re):
        _,ids,counts=np.unique(re,return_inverse=True,return_counts=True)
        return 1./counts[ids]/len(counts)*len(re)
    fitwt=balance(train['re'])
    devwt=balance(dev['re'])
    curves=[];candidates={}
    for mode,dim in zip(MODES,(2,3,4)):
        for alpha in ALPHAS:
            model=[]
            values=np.zeros_like(dev['loss'])
            for i in range(len(BOUND)):
                steps=np.where([band(t)==i for t in range(0,1200,20)])[0]
                G=train['gram'][:,steps,:dim,:dim].mean(1)*fitwt[:,None,None]
                c=train['target'][:,steps,:dim].mean(1)*fitwt[:,None]
                m=ridge(train[mode],G,c,alpha)
                X=dev[mode]
                x=np.column_stack((np.ones(len(X)),np.clip((X-m['mu'])/m['std'],-4,4)))
                a=(x@np.array(m['coef'])).clip(-1,1)
                gram=dev['gram'][:,steps,:dim,:dim];cross=dev['target'][:,steps,:dim]
                # Increment in physical MSE relative to the independent R, including clipping.
                values[:,steps]=(np.einsum('ni,ntij,nj->nt',a,gram,a)-2*np.einsum('ni,nti->nt',a,cross))*dev['unit'][:,None]**2
                model.append(m)
            scores=(dev['loss']+values)*devwt[:,None]
            criterion=float(.5*scores[:,:10].mean()+.5*scores[:,8:10].mean())
            curves.append(dict(mode=mode,alpha=alpha,criterion=criterion,delta200=float(np.mean(values[:,:10]*devwt[:,None])),
                               delta_late=float(np.mean(values[:,8:10]*devwt[:,None])),delta800=float(np.mean(values[:,:40]*devwt[:,None]))))
            candidates[mode,alpha]=model
    chosen={}
    for mode in MODES:
        best=min((row for row in curves if row['mode']==mode),key=lambda r:r['criterion'])
        chosen[mode]=dict(alpha=best['alpha'],model=candidates[mode,best['alpha']])
    return chosen,curves

def main(domain):
    configure()
    for seed in SEEDS:
        def get(role):
            path=CACHE/f'residual_{domain}_{role}_{seed}.npz'
            return dict(np.load(path)) if path.exists() else stats(domain,role,seed)
        train=get('fit');dev=get('dev')
        models,scores=estimate(train,dev)
        save(WEIGHTS/f'residual_{domain}_{seed}.json',models)
        save(OUT/f'residual_dev_{domain}_{seed}.json',scores)
        print(domain,seed,[(s['mode'],s['delta200']) for s in scores if models[s['mode']]['alpha']==s['alpha']],flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('domain',choices=['station','forced'])
    main(parser.parse_args().domain)
