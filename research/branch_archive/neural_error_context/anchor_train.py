"""Train a secondary operator around frozen spectral history, with matched data and source selection."""
import argparse
import json
import numpy as np
import pandas as pd
import torch
from dataset_v5 import ROOT,LOCAL,iterdata,Reference,file_hash
from fit_state import device
from spectral_state import prior_fields
from spectral_history import SpectralHistory
from transport_stencil import blocks
from anchored_transfer import Anchor,representation

@torch.no_grad()
def prepare(role,noq):
    folder=LOCAL/'anchor-stats';folder.mkdir(parents=True,exist_ok=True);path=folder/f'{role}-{int(noq)}.pt'
    identity=[file_hash(ROOT/p) for p in ['anchored_transfer.py','dataset_v5.py','spectral_history.py','spec_x_only_orig_42.pt']]
    if path.exists():
        obj=torch.load(path,map_location='cpu')
        if obj['identity']==identity:return obj['data'],obj['meta']
    sh=SpectralHistory();ref=Reference();data=[];meta=[]
    for raw,ids in iterdata(role):
        x,b,v,y=[raw[k].cuda() for k in ['x','b','v','y']]
        h,e=prior_fields(sh.hist,x);s=sh.from_prior(x,h,e);q=ref(x,b,v)
        f,p,u,r=representation(x,e if noq else q,h,e,s);error=blocks(y-s)
        g=(u@u.transpose(-1,-2))/128
        norm=p.square().mean(-1).clamp_min(1e-12).sqrt()
        d=(u*error.unsqueeze(-2)).mean(-1)
        unit=(x-x.mean(2,keepdim=True)).square().flatten(1).mean(1).clamp_min(4e-6)
        refs=torch.stack([(a-y).square().flatten(1).mean(1) for a in [s,e,h,q]],1)
        data.append(tuple(a.cpu() for a in (f,r,g,d,error.square().mean(-1),norm,unit,refs)));meta+=ids
    all_data=[torch.cat(v) for v in zip(*data)]
    tmp=path.with_suffix('.tmp');torch.save(dict(identity=identity,data=all_data,meta=meta),tmp);tmp.replace(path)
    return all_data,meta

def error(net,data,ids):
    f,r,g,d,base,norm=[a[ids].cuda() for a in data[:6]];a=net(f,r)
    if net.arm=='blend':a=a*norm
    e=base-2*(a*d).sum(-1)+(a[...,None,:]@g@a[...,None]).squeeze(-1).squeeze(-1)
    return e.flatten(1).mean(1),data[6][ids].cuda()

@torch.no_grad()
def val(net,sets):
    scores=[]
    for role,(data,meta) in sets.items():
        pred=torch.cat([error(net,data,ix)[0] for ix in np.array_split(np.arange(len(meta)),max(1,len(meta)//8))]).cpu().numpy()
        tab=pd.DataFrame(meta).join(pd.DataFrame(data[7].numpy(),columns=['s','e','h','q'])).assign(p=pred)
        agg=tab.groupby(['domain','file'])[['s','e','h','q','p']].mean().groupby('domain').mean()
        scores.append(float((agg.p/agg[['s','e','h','q']].min(1)).mean()))
    return scores

def run(args):
    device();roles=['fit']+(['sim_fit'] if args.tag=='multi' else [])
    hold=['source_selection']+(['sim_validation'] if args.tag=='multi' else [])
    for arm in args.arms:
        tr={r:prepare(r,arm=='x_only') for r in roles};va={r:prepare(r,arm=='x_only') for r in hold}
        prob={}
        for r,(_,ids) in tr.items():
            frame=pd.DataFrame(ids);p=1/(frame.groupby(['domain','file']).file.transform('count')*frame.groupby('domain').file.transform('nunique'))
            prob[r]=(p/p.sum()).to_numpy()
        for seed in args.seeds:
            torch.manual_seed(seed);rng=np.random.default_rng(seed);net=Anchor(arm).cuda();opt=torch.optim.AdamW(net.parameters(),lr=.0015)
            best=np.inf;rec=[]
            for step in range(args.steps+1):
                scores=None
                if step%150==0 or step==args.steps:
                    scores=val(net,va);criterion=np.log(scores).mean()
                    if criterion<best:
                        torch.save(dict(weights=net.state_dict(),step=step,seed=seed,budget=args.steps,source=scores),ROOT/f'anchor_{arm}_{args.tag}_{seed}.pt');best=criterion
                if step==args.steps:rec.append(dict(step=step,validation=json.dumps(scores)));break
                role=roles[step%len(roles)];data,meta=tr[role]
                ix=rng.choice(len(meta),12,p=prob[role]);errs,unit=error(net,data,ix);loss=(errs/unit).mean()
                opt.param_groups[0]['lr']=.0015 if step<args.steps*2/3 else .0004
                opt.zero_grad(set_to_none=True);loss.backward();g=torch.nn.utils.clip_grad_norm_(net.parameters(),2);opt.step()
                rec.append(dict(step=step,role=role,loss=loss.item(),grad=float(g),validation=json.dumps(scores) if scores else None))
            pd.DataFrame(rec).to_csv(ROOT/f'anchor_{arm}_{args.tag}_{seed}.csv',index=False);print(arm,seed,best,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',choices=['multi','orig'],default='orig');p.add_argument('--arms',nargs='+',default=['signed','power','amplitude','blend','x_only','no_support']);p.add_argument('--seeds',type=int,nargs='+',default=[42]);p.add_argument('--steps',type=int,default=1800);run(p.parse_args())
