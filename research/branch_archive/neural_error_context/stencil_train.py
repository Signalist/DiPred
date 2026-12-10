"""Sufficient statistics reproduce exact physical MSE for the learned local displacement action."""
import argparse
import json
import numpy as np
import pandas as pd
import torch
from fit_state import device
from dataset_v5 import ROOT,LOCAL,iterdata,Reference,file_hash
from spectral_state import restore_parts,prior_fields
from transport_stencil import blocks,design,Stencil

@torch.no_grad()
def prepare(role,noq):
    folder=LOCAL/'patch-stats';folder.mkdir(parents=True,exist_ok=True);path=folder/f'{role}-{int(noq)}.pt'
    key=file_hash(ROOT/'transport_stencil.py')+file_hash(ROOT/'dataset_v5.py')
    if path.exists():
        blob=torch.load(path,map_location='cpu')
        if blob['id']==key:return blob['data'],blob['meta']
    hist=restore_parts('learned_risk',42);ref=Reference();batches=[];meta=[]
    for raw,info in iterdata(role):
        x,b,v,y=[raw[k].cuda() for k in ('x','b','v','y')]
        h,e=prior_fields(hist,x);q=ref(x,b,v);f,p=design(x,e if noq else q,h,e)
        err=blocks(y-e);dot=(p*err.unsqueeze(-2)).mean(-1);cov=(p@p.transpose(-1,-2))/p.shape[-1]
        unit=(x-x.mean(2,keepdim=True)).square().flatten(1).mean(1).clamp_min(4e-6)
        rms=torch.stack([(k-y).square().flatten(1).mean(1) for k in (e,h,q)],1)
        batches.append(tuple(a.cpu() for a in [f,dot,cov,err.square().mean(-1),unit,rms]));meta+=info
    data=[torch.cat(parts) for parts in zip(*batches)];tmp=path.with_suffix('.tmp')
    torch.save(dict(id=key,data=data,meta=meta),tmp);tmp.replace(path)
    return data,meta

def loss(net,data,idx):
    f,g,k,base=(v[idx].cuda() for v in data[:4]);w=net(f)
    e=base-2*(w*g).sum(-1)+(w.unsqueeze(-2)@k@w.unsqueeze(-1)).squeeze(-1).squeeze(-1)
    return e.flatten(1).mean(1),data[4][idx].cuda()

@torch.no_grad()
def validate(net,va):
    scores=[]
    for role,(data,meta) in va.items():
        losses=torch.cat([loss(net,data,tmp)[0] for tmp in np.array_split(np.arange(len(meta)),max(1,len(meta)//8))]).cpu().numpy()
        tab=pd.DataFrame(meta).join(pd.DataFrame(data[5].numpy(),columns=['base','h','q'])).assign(pred=losses)
        tab=tab.groupby(['domain','file'])[['base','h','q','pred']].mean().groupby('domain').mean()
        scores.append(float((tab.pred/tab[['h','q','base']].min(1)).mean()))
    return scores

def train(args):
    device();roles=['fit']+(['sim_fit'] if args.tag=='multi' else [])
    hold=['source_selection']+(['sim_validation'] if args.tag=='multi' else [])
    for arm in args.arms:
        tr={r:prepare(r,arm=='x_only') for r in roles};va={r:prepare(r,arm=='x_only') for r in hold}
        probs={}
        for k,(_,ids) in tr.items():
            d=pd.DataFrame(ids);prior=1/(d.groupby(['domain','file']).file.transform('count')*d.groupby('domain').file.transform('nunique'))
            probs[k]=(prior/prior.sum()).to_numpy()
        for seed in args.seeds:
            npgen=np.random.default_rng(seed);torch.manual_seed(seed);net=Stencil(arm).cuda();opt=torch.optim.AdamW(net.parameters(),lr=.0014)
            out=[];best=np.inf
            for step in range(args.steps+1):
                scores=None
                if step%150==0 or step==args.steps:
                    scores=validate(net,va);crit=np.log(scores).mean()
                    if crit<best:torch.save(dict(weights=net.state_dict(),source=scores,step=step,seed=seed,budget=args.steps),ROOT/f'stencil_{arm}_{args.tag}_{seed}.pt');best=crit
                if step==args.steps:out.append(dict(step=step,val=json.dumps(scores)));break
                role=roles[step%len(tr)];data,meta=tr[role];ix=npgen.choice(len(meta),12,p=probs[role])
                raw,u=loss(net,data,ix);obj=(raw/u).mean()
                opt.param_groups[0]['lr']=.0014 if step<args.steps*2/3 else .00035
                opt.zero_grad(set_to_none=True);obj.backward();grad=torch.nn.utils.clip_grad_norm_(net.parameters(),2);opt.step()
                out.append(dict(step=step,role=role,loss=obj.item(),grad=float(grad),val=json.dumps(scores) if scores else None))
            pd.DataFrame(out).to_csv(ROOT/f'stencil_{arm}_{args.tag}_{seed}.csv',index=False);print(arm,seed,best,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',default='orig',choices=['multi','orig']);p.add_argument('--arms',nargs='+',default=['signed','power','blend','x_only']);p.add_argument('--seeds',type=int,nargs='+',default=[42]);p.add_argument('--steps',type=int,default=1800);train(p.parse_args())
