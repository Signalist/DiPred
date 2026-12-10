"""Train the projected operator on sufficient statistics of the exact physical field error."""
import argparse
import json
import time
import numpy as np
import pandas as pd
import torch
from dataset_v5 import ROOT,LOCAL,iterdata,Reference,file_hash
from fit_state import device
from projected_issue import geometry,representations,Projected,SpectralHistory,blocks

def weights(meta):
    df=pd.DataFrame(meta)
    p=1/(df.groupby(['domain','file']).file.transform('size')*df.groupby('domain').file.transform('nunique'))
    return (p/p.sum()).to_numpy()

@torch.inference_mode()
def prepare(role,arm):
    folder=LOCAL/'projected';folder.mkdir(parents=True,exist_ok=True)
    # Signed, power and mismatched representations share the same directions but use distinct inputs.
    dst=folder/f'{role}_{arm}.pt'
    files=['projected_issue.py','project_train.py','innovation_geometry.py','spec_x_only_orig_42.pt','spectral_history.py','spectral_state.py','dataset_v5.py']
    if role.startswith('sim_'):files +=[role+'_lineage.json',role+'_cache.json']
    identity={s:file_hash(ROOT/s) for s in files}
    if dst.exists():
        obj=torch.load(dst,map_location='cpu')
        if obj['identity']==identity:return obj['data'],obj['meta']
    ref=Reference();hist=SpectralHistory();data=[];meta=[]
    for raw,rows in iterdata(role):
        x,b,v,y=[raw[k].cuda() for k in ['x','b','v','y']]
        q=ref(x,b,v)
        h,e,s,d,qd,par,n=geometry(hist,x,q)
        f,u,scale=representations(x,h,e,s,d,qd,par,n,arm)
        target=blocks(y-s);dot=(u*target[...,None,:]).mean(-1)
        gram=u@u.transpose(-1,-2)/u.shape[-1]
        refvalues=torch.stack([(y-a).square().flatten(1).mean(-1) for a in (s,h,e,q)],1)
        data.append([a.cpu() for a in (f,scale,gram,dot,target.square().mean(-1),refvalues)])
        meta+=rows
    vals=[torch.cat(col,0) for col in zip(*data)]
    torch.save(dict(data=vals,meta=meta,identity=identity),dst.with_suffix('.tmp'));dst.with_suffix('.tmp').replace(dst)
    return vals,meta

def risk(net,data,ix):
    f,scale,g,z,base=[v[ix].cuda() for v in data[:5]];c=net(f,scale)
    dot=(c*z).sum(-1);energy=(c[...,None,:]@g@c[...,None]).flatten(-3).reshape_as(dot)
    return base-2*dot+energy,dot,energy

@torch.no_grad()
def evaluate(net,va):
    rec=[]
    for role,(data,meta) in va.items():
        results=[]
        for ix in np.array_split(np.arange(len(meta)),max(1,len(meta)//10)):
            err,dot,en=risk(net,data,ix)
            results.append(torch.stack([p.flatten(1).mean(-1) for p in (err,err[:,:5],err[:,-5:],dot,en)],1).cpu().numpy())
        tab=pd.DataFrame(meta).assign(role=role)
        tab[['mse','early','late','dot','energy']]=np.concatenate(results,axis=0)
        tab[['s','h','e','q']]=data[-1].numpy()
        rec.append(tab)
    frame=pd.concat(rec,ignore_index=True)
    scores={r:float(weights(z.to_dict('records'))@z.mse) for r,z in frame.groupby('role')}
    return float(np.mean(list(scores.values()))),scores,frame

def fit(args):
    device();tr=['fit']+(['sim_fit'] if args.tag=='multi' else []);va=['source_selection']+(['sim_validation'] if args.tag=='multi' else [])
    for arm in args.arms:
        data={r:prepare(r,arm) for r in tr+va}
        probs={r:weights(data[r][1]) for r in tr}
        for seed in args.seeds:
            torch.manual_seed(seed);rng=np.random.default_rng(seed)
            name=f'project_{arm}_{args.tag}_{seed}';net=Projected(arm).cuda();opt=torch.optim.AdamW(net.parameters(),lr=.001);best=np.inf;log=[];t0=time.monotonic()
            for step in range(args.steps+1):
                rec=dict(step=step)
                if step%150==0 or step==args.steps:
                    crit,scores,ev=evaluate(net,{r:data[r] for r in va});rec.update(scores)
                    if crit<best:
                        best=crit;ev.to_csv(ROOT/f'{name}_source.csv',index=False)
                        torch.save(dict(weights=net.state_dict(),step=step,scores=scores,seed=seed,arm=arm),ROOT/f'{name}.pt')
                if step<args.steps:
                    cols=[]
                    for role in tr:
                        g,m=data[role];ix=rng.choice(len(m),12//len(tr),p=probs[role]);cols.append(risk(net,g,ix))
                    er,dot,en=[torch.cat(v) for v in zip(*cols)]
                    loss=er.mean()/.02**2
                    opt.zero_grad(set_to_none=True);loss.backward();grad=torch.nn.utils.clip_grad_norm_(net.parameters(),3)
                    opt.param_groups[0]['lr']=.001 if step<args.steps*2/3 else .0003;opt.step()
                    rec.update(loss=float(loss),grad=float(grad),first=float(er[:,0].mean()),early=float(er[:,:5].mean()),late=float(er[:,-5:].mean()),dot=float(dot.mean()),energy=float(en.mean()),hidden_grad=float(net.net[0].weight.grad.norm()))
                log.append(rec)
            pd.DataFrame(log).to_csv(ROOT/f'{name}_curve.csv',index=False)
            print(name,best,time.monotonic()-t0,flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--tag',choices=['orig','multi'],default='orig');ap.add_argument('--arms',nargs='+',default=['signed','raw_q','parallel','x_only','power']);ap.add_argument('--steps',type=int,default=1500);ap.add_argument('--seeds',nargs='+',type=int,default=[42]);fit(ap.parse_args())
