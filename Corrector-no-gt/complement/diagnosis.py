"""Test branch value without re-fitting and estimate future reference reliability from prefix covariates."""
import argparse
import json
import numpy as np
import pandas as pd
from reliability.backbone import configure
from .data import CACHE,WEIGHTS,OUT,SEEDS,save
from .forks import collect,score,decisions,ACTIONS,CHANCES,weights

def thresholds_fit(domain):
    a=np.load(CACHE/f'residual_{domain}_fit_42.npz')
    z=a['prefix'];normal=a['loss']/a['unit'][:,None]**2
    # Above the source-median late error: criterion fixed on source. Predict continuous log risk, too.
    y=np.stack([np.log(np.maximum(normal[:,lo:hi].mean(1),1e-10)) for lo,hi in ((0,1),(0,10),(8,10),(18,20),(38,40),(58,60))],1)
    def model(ids):
        w=weights(a['re'][ids]);v=z[ids];mu=np.average(v,axis=0,weights=w)
        std=np.maximum(np.average((v-mu)**2,axis=0,weights=w)**.5,1e-5)
        x=np.column_stack([np.ones(len(v)),((v-mu)/std).clip(-4,4)])
        b=np.linalg.solve(x.T@(w[:,None]*x)+np.diag([.001]+[.5]*len(mu))*len(v),x.T@(w[:,None]*y[ids]))
        return dict(mu=mu.tolist(),std=std.tolist(),coef=b.tolist(),median=np.median(y[ids],axis=0).tolist(),mean=np.mean(y[ids],axis=0).tolist())
    cfg=model(np.ones(len(z),bool));save(WEIGHTS/f'reliability_{domain}.json',cfg)
    # Keep honest out-of-Re-fold source estimates distinct from fit trajectories.
    rows=[]
    for group in np.array_split(np.unique(a['re']),min(5,len(np.unique(a['re'])))):
        held=np.isin(a['re'],group);m=model(~held)
        rows.extend(reliability_scores(z[held],y[held],a['files'][held],a['starts'][held],a['re'][held],m))
    pd.DataFrame(rows).to_csv(OUT/f'reliability_{domain}_crossfit.csv.gz',index=False)

def reliability_scores(z,y,files,starts,res,model):
    x=np.column_stack([np.ones(len(z)),((z-model['mu'])/model['std']).clip(-4,4)])
    predicted=x@np.array(model['coef']);rows=[]
    for j,endpoint in enumerate(('first20','mean200','tail200','tail400','tail800','tail1200')):
        for i in range(len(z)):
            rows.append(dict(file=files[i],re=res[i],start=starts[i],period=endpoint,pred_logrisk=predicted[i,j],
                             true_logrisk=y[i,j],source_mean=model['mean'][j],high_truth=y[i,j]>model['median'][j],high_pred=predicted[i,j]>model['median'][j]))
    return rows

def diagnose(tag,domain,seed):
    from .data import cases,read
    from .policy import descriptors
    from .references import Reference
    from .seal import verify
    verify()
    df=collect(domain,'external',seed,target=tag,reference_domain=domain)
    models=json.loads((WEIGHTS/f'fork_{domain}_{seed}.json').read_text())
    all_rows=[]
    for h in CHANCES:
        err=df[[f'e{h}_{a}' for a in ACTIONS]].to_numpy()
        rules={'lead':score(df,models[f'lead{h}'],'lead',h),'state':score(df,models[f'state{h}'],'state',h),
               'off':np.zeros(len(df),int),'current':np.full(len(df),2),'support':np.where(df.x9>=.5,3,0),'oracle':err.argmin(1)}
        for k,v in rules.items():all_rows.append(decisions(df,v,h).assign(rule=k,horizon=h))
    pd.concat(all_rows).to_csv(OUT/f'fork_decisions_{tag}_{domain}_{seed}.csv.gz',index=False)
    if seed!=42:return
    rows=cases(tag);reference=Reference(domain);cfg=json.loads((WEIGHTS/f'reliability_{domain}.json').read_text());scores=[]
    import torch
    with torch.inference_mode():
        for i in range(0,len(rows),6):
            part=rows[i:i+6];x=read(part,0,20);ref=reference.build(x,1200)
            z=descriptors(x,ref,ref['R'][:,:,:20])[0]['prefix'].cpu().numpy()
            y=read(part,20,1200);err=(ref['R']-y).square().mean((1,3,4)).cpu().numpy()/ref['unit'].cpu().numpy()[:,None]**2
            risks=np.stack([np.log(np.maximum(err[:,l:r].mean(1),1e-10)) for l,r in ((0,20),(0,200),(160,200),(360,400),(760,800),(1160,1200))],1)
            scores.extend(reliability_scores(z,risks,[r['file'] for r in part],[r['start'] for r in part],[r['re'] for r in part],cfg))
    pd.DataFrame(scores).to_csv(OUT/f'reliability_{tag}_{domain}.csv.gz',index=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('task');p.add_argument('domain');p.add_argument('--tag');a=p.parse_args();configure()
    if a.task=='fit':thresholds_fit(a.domain)
    else:
        for seed in SEEDS:diagnose(a.tag,a.domain,seed)
