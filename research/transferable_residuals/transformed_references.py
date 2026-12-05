"""Issue optional training-only references on invertible observed-history velocity transforms."""
import argparse
import json
import os
from pathlib import Path
import numpy as np
import torch
from common import load
from fit_state import device
from state_data import file_hash
from issue import Issue
from law import Law
from mean.mean_model import restore
from prefix_reliability import batch,validate,Reliability,basis
from fit_state import probability
import pandas as pd

ROOT=Path(__file__).resolve().parent
LOCAL=Path(os.environ.get('DIPRED_VARIANT_CACHE','/tmp/dipred-affine-ref-train'))
GAINS=[.20,.60,1.80]


@torch.inference_mode()
def build():
    device();x,q,y,meta=batch('fit');m=x.mean(2,keepdim=True);model=Issue('strong');net=restore('biv',42,2250);prior=Law('separable')
    paths=[];LOCAL.mkdir(exist_ok=True)
    for gu,gv in [(GAINS[0],GAINS[1]),(GAINS[1],GAINS[0]),(GAINS[2],GAINS[2])]:
        coef=x.new_tensor([gu,gv])[None,:,None,None,None];out=[]
        for h,mm in zip(x.split(4),m.split(4)):
            v,z=model._prepare(mm+(h-mm)*coef);qq=v+net.location(z,prior.scale(z))
            out.append((mm+(qq-mm)/coef).cpu())
        tag=f'{gu:.2f}_{gv:.2f}';f=LOCAL/(tag+'.pt');torch.save(torch.cat(out),f);paths.append(dict(file=f.name,sha256=file_hash(f),gains=[gu,gv]))
    parent=json.loads((ROOT.parent/'reference_error_states'/'inputs.json').read_text())['fit']['cache']
    ledger=dict(records=paths,source_role='fit',source_cache=parent,model=file_hash(ROOT/'mean/biv_42_2250.pt'),strong=file_hash(ROOT.parent/'residual_state_20x20/weights/direct_long_42_best.pt'),
                physical_targets='unchanged actual y; no forecast supervision',backbone_calls=len(paths)*len(x),denoising_evaluations=len(paths)*len(x)*4,original_normalization=True)
    (ROOT/'variant_cache.json').write_text(json.dumps(ledger,indent=2)+'\n');print(len(x),len(paths),flush=True)


def train(seed,arms,steps):
    device();x,q,y,rows=batch('fit');va=batch('source_selection')
    refs=[q]
    for r in json.loads((ROOT/'variant_cache.json').read_text())['records']:
        path=LOCAL/r['file'];assert file_hash(path)==r['sha256'];refs.append(torch.load(path,map_location='cuda'))
    refs=torch.stack(refs);rng=np.random.default_rng(seed);idx=rng.choice(len(x),(steps,8),p=probability(rows));modes=rng.choice(4,(steps,8),p=[.5,.17,.17,.16])
    for arm in arms:
        torch.manual_seed(seed);net=Reliability('free' if arm=='free' else 'learned').cuda()
        opt=torch.optim.AdamW(net.parameters(),lr=.00075,weight_decay=.0001);best=float('inf');rowsout=[]
        for i in range(steps+1):
            val=None
            if i%150==0 or i==steps:
                val=validate(net,va)
                if np.mean(val)<best:
                    best=np.mean(val);torch.save(dict(weights=net.state_dict(),step=i,source=val),ROOT/f'variant_{arm}_{seed}.pt')
            if i==steps:rowsout.append(dict(step=i,nominal=val[0],stress=val[1]));break
            ix=idx[i];h=x[ix];reference=refs[modes[i],ix]
            _,s,_,_=basis(h,reference);pred=net(h,reference);loss=((pred-y[ix])/s.clamp_min(.0003)).square().mean()
            opt.param_groups[0]['lr']=.00075 if i<2100 else .0002;opt.zero_grad(set_to_none=True);loss.backward()
            g=torch.nn.utils.clip_grad_norm_(net.parameters(),2);opt.step()
            rowsout.append(dict(step=i,loss=float(loss),gradient=float(g),nominal=None if val is None else val[0],stress=None if val is None else val[1]))
        pd.DataFrame(rowsout).to_csv(ROOT/f'variant_{arm}_{seed}.csv',index=False);print(arm,seed,best,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['build','train']);p.add_argument('--seed',type=int,default=42);p.add_argument('--arms',nargs='+',default=['learned','free']);p.add_argument('--steps',type=int,default=3300)
    a=p.parse_args()
    if a.phase=='build':build()
    else:train(a.seed,a.arms,a.steps)
