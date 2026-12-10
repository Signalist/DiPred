"""Can a directly supervised conditional mean explain the regional flow gain?"""
import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from common import load
from evaluate_v2 import Evaluator
from fit_state import device,probability
from fit_transport import prepare
from law import Law,matrix,gaussian
from objectives import regions
from queries import linear_weights,query

ROOT=Path(__file__).resolve().parent


class Location(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(162,48,1),nn.SiLU(),nn.Conv2d(48,48,3,padding=1),
                 nn.SiLU(),nn.Conv2d(48,48,3,padding=1),nn.SiLU(),nn.Conv2d(48,40,1))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)

    def forward(self,z,s):
        code=self.net(torch.cat([z,(s/.02).log().flatten(1,2)],1))
        return .02*code.reshape_as(s)


def checkpoint(arm,seed):
    return ROOT/f'location_{arm}_{seed}.pt'


def model_from(arm,seed):
    m=Location().cuda().eval()
    m.load_state_dict(torch.load(checkpoint(arm,seed))['weights'])
    return m


def train():
    device()
    law=Law('separable')
    z,s,a,rows=prepare('fit',law)
    x,vscale,va,vr=prepare('source_selection',law)
    weight=linear_weights('cuda')[:3]
    unit=torch.load(ROOT.parent/'conditional_residual_transport/audit_scalar.pt')['query_unit'][:3].cuda()
    with torch.no_grad():
        w=matrix(vscale[:,None]*weight)
        sd=((law.cy@w@law.tx)*w).sum((-1,-2)).clamp_min(1e-16).sqrt()
        target=query(vscale*va)[:,:3]
    file_weight=torch.tensor(probability(vr),dtype=x.dtype,device=x.device)
    for seed in [42,7,109]:
        for arm in ['pixel','regions']:
            torch.manual_seed(seed)
            net=Location().cuda()
            opt=torch.optim.AdamW(net.parameters(),lr=.0005,weight_decay=.0001)
            order=np.random.default_rng(seed).choice(len(rows),(750,8),p=probability(rows))
            boxes=np.random.default_rng(seed+260)
            best=float('inf');logs=[]
            for step in range(751):
                score=None
                if step%75==0:
                    with torch.no_grad():
                        loc=torch.cat([net(x[i:i+8],vscale[i:i+8]) for i in range(0,len(x),8)])
                        score=float(file_weight@(gaussian(target-query(loc)[:,:3],sd)/unit).mean(-1))
                        if score<best:
                            best=score
                            torch.save(dict(weights=net.state_dict(),step=step,seed=seed,source=score),checkpoint(arm,seed))
                if step==750:
                    logs.append([step,None,score,None]);break
                ix=order[step]
                residual=(net(z[ix],s[ix])-a[ix]*s[ix])/.02
                pixel=residual.square().mean()
                projected=regions(residual,boxes).reshape(len(ix),4,3)[...,:2].square().mean()
                loss=pixel if arm=='pixel' else (pixel+projected)/2
                opt.zero_grad(set_to_none=True);loss.backward()
                g=torch.nn.utils.clip_grad_norm_(net.parameters(),3);opt.step()
                logs.append([step,float(loss.detach()),score,float(g)])
            with (ROOT/f'location_{arm}_{seed}_curve.csv').open('w') as f:
                wr=csv.writer(f);wr.writerow(['step','fit_loss','source_crps','grad']);wr.writerows(logs)
            print(seed,arm,best,flush=True)


@torch.inference_mode()
def evaluate(external):
    from transfer import CACHE
    from common import legal
    import json
    device(); ev=Evaluator('campaign');law=ev.priors['separable']
    models={f'location_{arm}_{seed}':model_from(arm,seed) for arm in ['pixel','regions'] for seed in [42,7,109]}
    def score(z,e,meta,seed):
        scale=law.scale(z)
        base=law.sample(scale,32,torch.Generator(device='cuda').manual_seed(seed))
        for name,net in models.items():
            sample=net(z,scale)[None]+base
            vals=query(sample);truth=query(e)
            from scoring import empirical_crps
            lo,hi=torch.quantile(vals,vals.new_tensor([.05,.95]),dim=0)
            ev.scores(meta,name,32,truth,empirical_crps(vals,truth),lo,hi)
            err=sample.mean(0)-e
            ev.fields.extend(dict(**r,arm=name,mse=ms,direct_location_mse=loc) for r,ms,loc in zip(meta,err.square().flatten(1).mean(1).tolist(),(net(z,scale)-e).square().flatten(1).mean(1).tolist()))
    if external:
        from state_data import file_hash
        release=json.loads((ROOT/'transfer_cache.json').read_text())
        for j,r in enumerate(release['rows']):
            p=CACHE/r['cache'];assert file_hash(p)==r['sha256'];data=torch.load(p,map_location='cuda')
            for ref in ['dipred_direct','dipred_native','fno_native']:
                b=data['fno'] if ref=='fno_native' else data['b']
                v=data['v'] if ref=='dipred_direct' else b
                score(legal(data['x'],b,v),data['y']-v,[dict(split=r['domain'],reference=ref,file=r['file'],origin=o) for o in r['origins']],30014+j)
    else:
        for role in ['source_selection','development','historical']:
            data=load(role)
            for j in range(0,len(data['rows']),2):
                sl=slice(j,j+2)
                score(data['z'][sl].cuda(),data['e'][sl].cuda(),[dict(split=role,reference='dipred_direct',**r) for r in data['rows'][sl]],15004+j)
    tag='external' if external else 'old'
    for key,ls in [('queries',ev.out),('point',ev.fields)]:
        pd.DataFrame(ls).to_csv(ROOT/f'location_{tag}_{key}.csv.gz',index=False)


if __name__=='__main__':
    train();evaluate(False);evaluate(True)
