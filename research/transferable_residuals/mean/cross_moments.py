"""Fit-only moment weights from disjoint real residuals; absolute no scale-model dependency."""
import argparse
import json
import numpy as np
from mean_model import HERE,torch
from common import load
from fit_state import device,probability
import importlib.util
_spec=importlib.util.spec_from_file_location('route_a_training',HERE/'train.py')
_module=importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
train=_module.train

def scaled(data,mask):
    z,e=data['z'][mask].cuda(),data['e'][mask].cuda()
    s=torch.full_like(e,.02)
    return z,s,e/.02,[a for i,a in enumerate(data['rows']) if mask[i]]

def compute(data,arm):
    z,s,a,meta=data
    files=np.array([r['file'] for r in meta]);orig=np.array([r['origin'] for r in meta]);re=np.array([r['re'] for r in meta])
    if arm in ('cf_file','cf_var','cf_var_pool'):
        support=(files[:,None]==files)&(abs(orig[:,None]-orig)>=40)
    elif arm=='cf_condition':
        support=(files[:,None]!=files)&(re[:,None]==re)
    elif arm=='cf_global':
        support=files[:,None]!=files
    else:
        raise ValueError(arm)
    counts=support.sum(1)
    assert not np.diag(support).any() and counts.min()>0
    # Other source files receive equal mass, independently of their number of origins.
    w=torch.as_tensor(support*probability(meta)[None],device='cuda',dtype=z.dtype)
    w=w/w.sum(1,keepdim=True)
    av=(w@a.square().flatten(1)).reshape_as(a)
    if arm in ('cf_var','cf_var_pool'):
        mean=(w@a.flatten(1)).reshape_as(a)
        correction=1-w.square().sum(1,keepdim=True)
        av=(av-mean.square()).clamp_min(0)/correction.view(-1,1,1,1,1)
        if arm=='cf_var_pool':
            av=torch.nn.functional.avg_pool3d(av,3,stride=1,padding=1,count_include_pad=False)
    assert torch.isfinite(av).all()
    return (av+.01).reciprocal(),dict(support_min=int(counts.min()),support_max=int(counts.max()),
        observed_files=int(len(set(files))),any_self=bool(np.diag(support).any()),minimum_gap=40 if arm in ('cf_file','cf_var','cf_var_pool') else None)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--arms',nargs='+',default=['cf_file','cf_condition','cf_global'])
    p.add_argument('--seeds',nargs='+',type=int,default=[42]);p.add_argument('--fit-holdout',action='store_true')
    a=p.parse_args();device()
    d=load('fit')
    if a.fit_holdout:
        use=np.array([r['re'] not in (11420.,24204.) for r in d['rows']])
        valid=scaled(d,~use);out=HERE/'fit_holdout'
    else:
        use=np.ones(len(d['rows']),dtype=bool)
        vd=load('source_selection')
        valid=scaled(vd,np.ones(len(vd['rows']),dtype=bool));out=HERE
    fit=scaled(d,use)
    for arm in a.arms:
        weight,info=compute(fit,arm)
        (out/f'{arm}_support.json').write_text(json.dumps(info,indent=2)+'\n')
        for seed in a.seeds:
            train(arm,seed,fit,valid,None,2250,out,weight)
