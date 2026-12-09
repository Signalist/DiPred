"""B intra-publication credit assignment at four five-frame internal locations."""
import argparse
import json
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
from research.physical_state.score import Scores
from research.predictive_coupling.evaluate import KEYS,extra
from .cl_tape import tape
from .core import Endpoints, OUT, ROLES, cases, dump, sha, module_hash
from .overlap_kernel import pix

SEEDS=(42,7,109)
REGIMES=('fixed','stop','full')
from .overlap_kernel import issue

def fit():
    ep=Endpoints();initial_hash=module_hash(ep.n)
    seq,rows=cases('fit')
    base=tape(seq,rows).cuda();seq=seq.cuda()
    heads={};logs=[];cost=[]
    for seed in SEEDS:
        for regime in REGIMES:
            # Shared identity shrinkage initialization, all start with S itself.
            w=nn.Parameter(torch.zeros(3,10,10,device='cuda'))
            opt=torch.optim.AdamW([w],lr=.004,weight_decay=.001)
            rng=np.random.RandomState(seed)
            torch.cuda.synchronize();t=time.monotonic();torch.cuda.reset_peak_memory_stats()
            for it in range(144):
                idx=rng.choice(len(rows),4,replace=False);j=rng.randint(9)
                h=seq[idx,:,20*j:20*j+20];s=base[idx,j]
                p=issue(ep.n,h,s,w,regime,True)
                y=seq[idx,:,20*j+20:20*j+40]
                loss=((p-y)/.025).square().mean()
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                logs.append([regime,seed,it+1,j+1,float(loss)])
            torch.cuda.synchronize()
            cost.append(dict(regime=regime,seed=seed,updates=144,targets=576,
                native_sample_calls=1728,seconds=time.monotonic()-t,peak_MiB=torch.cuda.max_memory_allocated()/2**20))
            heads[f'{regime}/{seed}']=w.detach().cpu()
            print(regime,seed,cost[-1]['seconds'],flush=True)
    assert initial_hash==module_hash(ep.n) and all(p.grad is None for p in ep.n.parameters())
    torch.save(heads,OUT/'substeps-B.pt')
    pd.DataFrame(logs,columns=['regime','seed','update','block','loss']).to_csv(OUT/'substeps-loss.csv.gz',index=False)
    dump(OUT/'substeps-lock.json',dict(sha256=sha(OUT/'substeps-B.pt'),cost=cost,native_hash=initial_hash,
        reason='On source CL-7, a later auxiliary origin improved dynamic and tail; adding the earlier origin/observed overlap did worse. Test one further dyadic subdivision.',
        gate='Same 3% dynamic and 3% tail improvement over strong incumbents, total noninferiority 1%, paired file CI and domain replication. All fit before held scores.'))

@torch.no_grad()
def evaluate(role):
    ep=Endpoints()
    heads=torch.load(OUT/'substeps-B.pt',map_location='cuda')
    uv,rows=cases(role);strong=tape(uv,rows)
    scores=Scores(rows);extras=[]
    for i in range(0,len(uv),6):
        seq=uv[i:i+6]
        initial=h=seq[:,:,:20].cuda()
        last={}
        for j in range(9):
            s=strong[i:i+len(h),j].cuda()
            issued={'CL-7':s,'unit':issue(ep.n,h,s,torch.eye(10,device=h.device).expand(3,-1,-1),'full')}
            for name,w in heads.items():
                issued[name]=issue(ep.n,h,s,w,name.split('/')[0])
            y=seq[:,:,20*j+20:20*j+40].cuda()
            for arm,p in issued.items():
                scores.add(i,j,arm,p,y,initial)
                extras.extend(extra(p,y,last.get(arm,initial[:,:,-1]),h[:,:,-1]).reshape(-1,3).tolist())
                last[arm]=p[:,:,-1]
            h=y
    d=pd.DataFrame(scores.blocks,columns=KEYS+scores.keys)
    d[['phase','increment','boundary']]=extras
    d.to_csv(OUT/f'substeps-{role}-blocks.csv.gz',index=False,float_format='%.10g')
    pd.DataFrame(scores.frames,columns=KEYS+['frame','mse']).to_csv(OUT/f'substeps-{role}-frames.csv.gz',index=False,float_format='%.10g')
    print(role,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=('fit','evaluate'));ap.add_argument('roles',nargs='*')
    a=ap.parse_args()
    if a.action=='fit':fit()
    else:
        assert sha(OUT/'substeps-B.pt')==json.loads((OUT/'substeps-lock.json').read_text())['sha256']
        for role in a.roles or ROLES:evaluate(role)
