"""File-paired 9-window scores; failed subsequent issues retain infinite cohort loss."""
import argparse
import json
import numpy as np
import pandas as pd
import torch
from research.physical_state.score import Scores
from research.predictive_coupling.evaluate import KEYS,extra
from research.predictive_coupling.rollout import numerical
from .core import Endpoints, OUT, ROLES, cases, sha, tapes
from .deploy import Forecast
from .diagnostics import load

@torch.no_grad()
def btape(ep,seq,rows):
    tape=[]
    for i in range(0,len(rows),5):
        uv=seq[i:i+5].cuda()
        stream=Forecast(uv[:,:,:20],'B','stack',ep=ep)
        fields=[]
        for j in range(9):
            stream.issue()
            fields.append(torch.stack((stream.b,stream.s),1).cpu())
            stream.reveal(uv[:,:,20*j+20:20*j+40])
        tape.append(torch.stack(fields,1))
    return torch.cat(tape)

def publish(stream,uv):
    fields=[]
    for j in range(9):
        try:
            p=stream.issue()
        except (RuntimeError,ValueError,AssertionError) as exc:
            if not numerical(exc):raise
            if len(uv)>1:raise ArithmeticError from exc
            return fields,str(exc) or type(exc).__name__
        if not torch.isfinite(p).all():
            if len(uv)>1:raise ArithmeticError('isolate origin')
            return fields,'nonfinite output'
        fields.append(p)
        if stream.proto=='B':
            stream.reveal(uv[:,:,20*j+20:20*j+40].cuda())
    return fields,''

@torch.no_grad()
def evaluate(ep,seq,rows,pair,net,spec,name):
    scores=Scores(rows); extras=[];failed=[]
    def batch(i,n):
        uv=seq[i:i+n]
        initial=uv[:,:,:20].cuda().contiguous()
        pack=None if pair is None else pair[i:i+n].cuda()
        stream=Forecast(initial,spec['protocol'],spec['anchor'],net,ep,pack)
        try:
            issued,reason=publish(stream,uv)
        except ArithmeticError:
            cut=n//2
            batch(i,cut);batch(i+cut,n-cut)
            return
        previous=truth_previous=initial[:,:,-1]
        if reason:
            failed.append([name,rows[i]['file'],rows[i]['start'],len(issued)+1,reason])
        for j in range(9):
            y=uv[:,:,20*j+20:20*j+40].cuda()
            valid=j<len(issued)
            p=issued[j] if valid else torch.zeros_like(y)
            scores.add(i,j,name,p,y,initial)
            vals=extra(p,y,previous,truth_previous)
            if not valid:
                vals[:]=np.inf
                for k in range(-2*n,0):
                    scores.blocks[k]=(*scores.blocks[k][:7],*([np.inf]*(len(scores.keys)-1)),1.)
                    for t in range(20):
                        ix=k*20+t
                        scores.frames[ix]=(*scores.frames[ix][:-1],np.inf)
            extras.extend(vals.reshape(-1,3).tolist())
            previous,truth_previous=p[:,:,-1],y[:,:,-1]
    # The archived affine release contains a tree observer and used batches of five.
    size=5 if spec['anchor']=='affine' else 6
    for i in range(0,len(rows),size):batch(i,min(size,len(rows)-i))
    blocks=pd.DataFrame(scores.blocks,columns=KEYS+scores.keys)
    blocks[['phase','increment','boundary']]=extras
    return (blocks,pd.DataFrame(scores.frames,columns=KEYS+['frame','mse']),
            pd.DataFrame(failed,columns=['arm','file','start','first_missing','reason']))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--roles',nargs='+',default=ROLES)
    ap.add_argument('--shard',required=True,choices=('core','follow','h3','cold','affine','affineab','stack'))
    args=ap.parse_args()
    shard=args.shard
    lock=json.loads((OUT/f'candidate-lock-{shard}.json').read_text())
    ep=Endpoints()
    for proto in ('B' if shard=='stack' else 'A',):
        specs={}
        for name,digest in lock['runs'].items():
            if name.startswith(proto+'-'):
                assert sha(OUT/(name+'.pt'))==digest
                specs[name]=load(name)
        for anchor in {'core':['corr'],'follow':[],'h3':[],'cold':[],'affine':['affine'],'affineab':[],'stack':['stack']}[shard]:
            specs['ref/'+anchor]=(None,dict(anchor=anchor,protocol=proto))
        for role in args.roles:
            if shard=='affineab' and role!='selection':continue
            if proto=='B' and role!='extra26':
                seq,rows,pair=tapes(role,proto)
            else:
                seq,rows=cases(role)
                pair=btape(ep,seq,rows) if proto=='B' else None
            sections=[[],[],[]]
            for name,(net,spec) in specs.items():
                if role!='selection' and name in lock['source_only']:continue
                parts=evaluate(ep,seq,rows,pair,net,spec,name)
                for section,part in zip(sections,parts):section.append(part)
            for section,suffix in zip(sections,('blocks','frames','failures')):
                pd.concat(section,ignore_index=True).to_csv(OUT/f'{role}-{proto}-{shard}-{suffix}.csv.gz',index=False,float_format='%.10g')
            print(role,proto,len(sections[0]),flush=True)

if __name__=='__main__':main()
