"""Folding and risk aggregation applied only to included source families."""
import argparse
import hashlib
import json
import math
import time
import numpy as np
import pandas as pd
from scipy.optimize import minimize
import torch
from torch import nn
from risk_data import HERE,FAMILIES,HOLDS,load,probs,sha,device
from risk_model import model,field_bank


def tags(route,fold,arm,seed,steps):
    return f'{route}_{fold}_{arm}_{seed}_{steps}'


def group_pack(family,part,route):
    pack=load(family,part);a=pack['arrays'];rates=probs(pack['rows'])
    vals={k:a[k].cuda() for k in ('x','y','h','b','v')}
    if route=='issued':
        vals['lib']=a['lib'].cuda()
    return dict(**vals,rows=pack['rows'],prob=rates)


def fit_reference(fit):
    matrices=[]
    for g,d in fit.items():
        grams=[]
        for i in range(0,len(d['x']),8):
            error=(d['h'][i:i+8]-d['y'][i:i+8,:,None]).transpose(1,2).flatten(2)
            grams.append(((error@error.transpose(1,2))/error.size(-1)).double().cpu().numpy())
        mat=np.einsum('n,nij->ij',d['prob'],np.concatenate(grams))
        matrices.append(mat/max(mat[1,1],1e-14))
    gram=np.mean(matrices,0);size=len(gram)
    opt=minimize(lambda w:(w@gram@w,2*gram@w),np.full(size,1/size),jac=True,bounds=[(0,1)]*size,
                 constraints=dict(type='eq',fun=lambda w:w.sum()-1,jac=lambda w:np.ones_like(w)),
                 method='SLSQP',options=dict(ftol=1e-12,maxiter=400))
    assert opt.success, opt.message
    return opt.x


def history_prediction(h,w):
    return (h*torch.as_tensor(w,device=h.device,dtype=h.dtype)[None,None,:,None,None,None]).sum(2)


@torch.no_grad()
def ref_risk(d,w):
    risks=[]
    for i in range(0,len(d['x']),8):
        pred=history_prediction(d['h'][i:i+8],w)
        risks.extend((pred-d['y'][i:i+8]).square().flatten(1).mean(1).tolist())
    val=float(np.dot(d['prob'],risks))
    assert val>1.e-14
    return val


def batch(d,ix,route,hist):
    lib=d['lib'][ix] if route=='issued' else None
    bank=field_bank(d['h'][ix],d['b'][ix],d['v'][ix],lib,route,hist)
    return d['x'][ix],bank,d['y'][ix]


@torch.no_grad()
def validation(m,data,valunits,route,hist):
    ret={}
    for g,d in data.items():
        err=[]
        for i in range(0,len(d['rows']),8):
            x,f,y=batch(d,slice(i,i+8),route,hist)
            err.extend((m(x,f)-y).square().flatten(1).mean(1).tolist())
        ret[g]=float(np.dot(d['prob'],err))
    ratios=[ret[g]/valunits[g] for g in data]
    return float(np.mean(ratios)),float(max(ratios)),ret


def run(route,fold,arms,seed,steps):
    names=[g for g in FAMILIES if g!=fold]
    assert fold=='all' or fold in HOLDS
    assert route!='issued' or fold=='all'
    source=json.loads((HERE/'source_cache.json').read_text())
    active={f'{part}_{g}.pt':source[f'{part}_{g}.pt']['sha256'] for g in names for part in ('fit','val')}
    fit={g:group_pack(g,'fit',route) for g in names}
    val={g:group_pack(g,'val',route) for g in names}
    w=fit_reference(fit)
    units={g:ref_risk(fit[g],w) for g in names}
    vu={g:ref_risk(val[g],w) for g in names}
    ref=dict(route=route,fold=fold,active=names,history_coefficients=w.tolist(),
             units=units,validation_history_mse=vu,source=active)
    path=HERE/f'{route}_{fold}_reference.json'
    if path.exists():
        old=json.loads(path.read_text())
        assert old['active']==names and np.allclose(old['history_coefficients'],w,atol=1e-7)
    else:
        path.write_text(json.dumps(ref,indent=2)+'\n')
    group_units=torch.tensor([units[g] for g in names],device='cuda')
    legacy_units=None
    if any(arm.endswith('legacy') for arm in arms):
        assert route=='issued' and fold=='all'
        values=[]
        for g in names:
            d=fit[g];vals=[]
            for i in range(0,len(d['rows']),8):
                vals.extend((d['lib'][i:i+8,:,0]-d['y'][i:i+8]).square().flatten(1).mean(1).tolist())
            values.append(float(np.dot(d['prob'],vals)))
        legacy_units=torch.tensor(values,device='cuda')
        (HERE/'legacy_units.json').write_text(json.dumps(dict(zip(names,values)),indent=2)+'\n')
    for arm in arms:
        robust=arm.endswith('robust');hist=arm.startswith('hist');legacy=arm.endswith('legacy')
        denominator=legacy_units if legacy else group_units
        tag=tags(route,fold,arm,seed,steps)
        rng=np.random.default_rng(seed)
        order={g:rng.choice(len(fit[g]['rows']),(steps,2),p=fit[g]['prob']) for g in names}
        order_hash=hashlib.sha256(b''.join(v.tobytes() for v in order.values())).hexdigest()
        torch.manual_seed(seed);m=model().cuda()
        opt=torch.optim.AdamW(m.parameters(),lr=.001)
        ema=torch.zeros(len(names),device='cuda');best=float('inf');logs=[];start=time.perf_counter()
        for step in range(steps+1):
            row=dict(step=step)
            if step%150==0 or step==steps:
                score,worst,detail=validation(m,val,vu,route,hist)
                row.update(validation=score,worst_validation=worst)
                row.update({'val_'+g:v for g,v in detail.items()})
                if score<best:
                    best=score
                    torch.save(dict(weights=m.state_dict(),route=route,arm=arm,fold=fold,seed=seed,
                              steps=steps,selected=step,criterion=score),HERE/(tag+'.pt'))
                print(tag,step,round(score,5),round(worst,5),flush=True)
            if step<steps:
                selected=[batch(fit[g],order[g][step],route,hist) for g in names]
                x,bank,y=[torch.cat(z) for z in zip(*selected)]
                p=m(x,bank)
                seq=(p-y).square().mean((1,3,4))
                physical=seq.mean(1).reshape(len(names),2).mean(1)
                risks=physical/denominator-1
                weights=.2/len(names)+.8*(4*ema).softmax(0) if robust else torch.ones_like(ema)/len(names)
                if legacy:
                    weights=risks.new_tensor([1/3 if g=='source' else 1/12 if g.startswith('numerical_') else 1/6 for g in names])
                loss=weights@risks
                opt.zero_grad(set_to_none=True);loss.backward();gn=nn.utils.clip_grad_norm_(m.parameters(),3)
                opt.param_groups[0]['lr']=.001 if step<steps*2/3 else .00025
                opt.step()
                with torch.no_grad():ema.mul_(.95).add_(risks,alpha=.05)
                row.update(grad=float(gn),loss=float(loss),first=float(seq[:,0].mean()),first5=float(seq[:,:5].mean()),
                           last5=float(seq[:,-5:].mean()),effective_groups=float(1/weights.square().sum()))
                for g,q,rr in zip(names,weights.tolist(),physical.tolist()):
                    row['weight_'+g]=q;row['risk_'+g]=rr
            row['seconds']=time.perf_counter()-start
            logs.append(row)
            if step%150==0 or step==steps:
                pd.DataFrame(logs).to_csv(HERE/(tag+'_curve.csv.gz'),index=False)
        ck=torch.load(HERE/(tag+'.pt'),map_location='cpu')
        rec=dict(tag=tag,route=route,fold=fold,arm=arm,seed=seed,budget=steps,selected=ck['selected'],
                 source_only=True,active=names,order_sha=order_hash,weight_sha=sha(HERE/(tag+'.pt')),
                 reference_sha=sha(path),params=sum(v.numel() for v in m.parameters()),sample_presentations=steps*2*len(names),
                 seconds=time.perf_counter()-start)
        (HERE/(tag+'_receipt.json')).write_text(json.dumps(rec,indent=2)+'\n')
    del fit,val
    torch.cuda.empty_cache()


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--route',choices=['clean','issued'],default='clean')
    a.add_argument('--folds',nargs='+',choices=['all',*HOLDS],default=['all',*HOLDS])
    a.add_argument('--arms',nargs='+',choices=['full_erm','full_robust','hist_erm','hist_robust','full_legacy','hist_legacy'],
                   default=['full_erm','full_robust','hist_erm','hist_robust'])
    a.add_argument('--seeds',nargs='+',type=int,default=[42]);a.add_argument('--steps',type=int,default=900)
    cfg=a.parse_args();device()
    for fold in cfg.folds:
        for s in cfg.seeds:
            run(cfg.route,fold,cfg.arms,s,cfg.steps)
