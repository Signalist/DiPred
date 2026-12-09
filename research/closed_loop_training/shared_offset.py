"""Replicate the original source-fitted offset on its eight-coefficient B incumbent."""
import argparse
import json
import time
import numpy as np
import pandas as pd
import torch
from research.physical_state.common_only import SharedForecast
from research.physical_state.score import Scores
from research.predictive_coupling.evaluate import KEYS,extra
from .core import Endpoints,OUT,ROLES,cases,dump,sha,tapes
from .overlap import base_field,feature,pix,prediction

SEEDS=(42,7,109)
class OffsetForecast:
    def __init__(self,observed,weight,base=None):
        self.ref=SharedForecast(observed,'B',base=base)
        self.w=weight.to(self.ref.h)
    @torch.no_grad()
    def issue(self):
        h=self.ref.h
        s=self.ref.issue()
        q=self.ref.base.e.native(torch.cat([h[:,:,-10:],s[:,:,:10]],2).contiguous())[:,:,:10]
        return prediction(s,q-s[:,:,10:],self.w,'offset')
    def reveal(self,y):
        if y.shape!=self.ref.h.shape or not y.isfinite().all():raise ValueError('Expected complete measured window')
        self.ref.reveal(y)

@torch.no_grad()
def fit():
    ep=Endpoints()
    seq,rows,pair=tapes('fit','B')
    rng={s:np.random.RandomState(s) for s in SEEDS}
    stats={};heads={};calls=0
    torch.cuda.synchronize();t=time.monotonic();torch.cuda.reset_peak_memory_stats()
    for i in range(0,len(seq),5):
        uv=seq[i:i+5].cuda();h=uv[:,:,:20];r=torch.zeros_like(h)
        for j in range(9):
            b,p=pair[i:i+len(h),j].cuda().unbind(1);s=base_field('B',h,r,b,p)
            y=uv[:,:,20*j+20:20*j+40];target=pix(y-s);ids={}
            for seed in SEEDS:ids[seed]=rng[seed].choice(len(target),len(target)//4,replace=False)
            for kind in ('offset','same_origin'):
                v=pix(feature(ep,h,s,b,kind))
                calls+=len(h)
                for seed in SEEDS:
                    a=v[ids[seed]].double();z=target[ids[seed]].double()
                    xx,xy=stats.get((kind,seed),(0,0));stats[kind,seed]=xx+a.T@a,xy+a.T@z
            h=y;r=h-b
    for (kind,seed),(xx,xy) in stats.items():
        heads[f'{kind}/{seed}']=torch.linalg.solve(xx+.03*xx.diagonal().mean()*torch.eye(20,device='cuda'),xy).float().cpu()
    heads['original']=torch.load(OUT/'overlap-B.pt')['offset']
    torch.cuda.synchronize()
    torch.save(heads,OUT/'shared-offset.pt')
    dump(OUT/'shared-offset-lock.json',dict(sha256=sha(OUT/'shared-offset.pt'),original_source_weight=sha(OUT/'overlap-B.pt'),
        native_calls_joint=calls,windows=369,seconds=time.monotonic()-t,peak_MiB=torch.cuda.max_memory_allocated()/2**20,
        note='Original 100% source fit already frozen at dc49038a9. Supplementary replication added after CL panel replay. Identical 20x40 feature, ridge and seeds, 25% subsets. No held selection.'))

@torch.no_grad()
def evaluate(role):
    ep=Endpoints();heads=torch.load(OUT/'shared-offset.pt',map_location='cuda')
    assert sha(OUT/'shared-offset.pt')==json.loads((OUT/'shared-offset-lock.json').read_text())['sha256']
    seq,rows=cases(role);scores=Scores(rows);extras=[];parity=[]
    for i in range(0,len(seq),5):
        uv=seq[i:i+5].cuda();x=uv[:,:,:20];ref=SharedForecast(x,'B',base=ep.base)
        live=OffsetForecast(x,heads['original'],ep.base) if role=='selection' and i==0 else None
        prev={}
        for j in range(9):
            h=ref.h;s=ref.issue()
            shifted=feature(ep,h,s,None,'offset');same=feature(ep,h,s,None,'same_origin')
            issued={'shared':s}
            for key,w in heads.items():
                v=same if key.startswith('same_origin/') else shifted
                issued[key]=prediction(s,v,w,'offset')
            if live is not None:parity.append(float((live.issue()-issued['original']).abs().max()))
            y=uv[:,:,20*j+20:20*j+40]
            for arm,p in issued.items():
                scores.add(i,j,arm,p,y,x)
                extras.extend(extra(p,y,prev.get(arm,x[:,:,-1]),h[:,:,-1]).reshape(-1,3).tolist())
                prev[arm]=p[:,:,-1]
            ref.reveal(y)
            if live is not None:live.reveal(y)
    if parity:
        assert max(parity)<1.e-6
        dump(OUT/'live-shared-offset.json',dict(maximum_difference=max(parity),windows=len(parity),batch=5))
    df=pd.DataFrame(scores.blocks,columns=KEYS+scores.keys);df[['phase','increment','boundary']]=extras
    df.to_csv(OUT/f'shared-offset-{role}-blocks.csv.gz',index=False,float_format='%.10g')
    pd.DataFrame(scores.frames,columns=KEYS+['frame','mse']).to_csv(OUT/f'shared-offset-{role}-frames.csv.gz',index=False,float_format='%.10g')
    print(role,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['fit','evaluate']);ap.add_argument('roles',nargs='*')
    a=ap.parse_args()
    if a.action=='fit':fit()
    else:
        for role in a.roles or ROLES:evaluate(role)
