"""Paired real-trajectory A/B fits and source-only learning curves."""
import argparse
import json
import math
import os
import time
import numpy as np
import pandas as pd
import torch
from .core import (Endpoints, OUT, ROOT, PILOT, cases, dump, module_hash, network,
                   reference_tape, sha, step, tapes, UNIT)

def tag(proto,anchor,kind,regime,seed,steps,horizon,no_action,spatial,wide):
    extra=('-noaction' if no_action else '')+('-space' if spatial else '')+('-allfit' if wide else '')
    return f'{proto}-{anchor}-{kind}-{regime}-s{seed}-n{steps}-h{horizon}{extra}'

def duration():
    torch.cuda.synchronize()
    return time.monotonic()

def source(proto,anchor,ids,ep):
    if anchor in ('stack','affine'):
        seq,rows,pair=tapes('fit',proto)
        return seq[ids],pair[ids],rows
    seq,rows=cases('fit')
    seq=seq[ids]
    cache=ROOT/'.cache'/'closed-loop-training'
    cache.mkdir(exist_ok=True)
    path=cache/('corr-4764-'+('_'.join(map(str,ids)))+'.pt')
    if path.exists():
        fields=torch.load(path,map_location='cpu')
    else:
        fields=reference_tape(ep,seq,anchor)
        temp=path.with_suffix(f".{os.getpid()}.partial")
        torch.save(fields,temp)
        temp.replace(path)
    return seq,fields,rows

def cached_input(seq,tape,idx,j,proto):
    b,s=tape[idx,j].cuda().unbind(1)
    if j==0:
        h=seq[idx,:,:20].cuda()
        r=torch.zeros_like(h)
    else:
        prev_b,prev_s=tape[idx,j-1].cuda().unbind(1)
        h=seq[idx,:,20*j:20*j+20].cuda() if proto=='B' else prev_s
        r=h-prev_b
    return h,r,b,s

@torch.no_grad()
def validation(ep,net,proto,anchor,val,pair):
    metrics=[]
    for start in range(0,len(val),5):
        uv=val[start:start+5].cuda()
        x=h=uv[:,:,:20].contiguous()
        r=torch.zeros_like(h)
        for j in range(9):
            if proto=='A':
                p,b,_=step(ep,net,anchor,x,h,r,j)
            else:
                b,s=pair[start:start+len(x),j].cuda().unbind(1)
                p=net.field(h,r,b,s,j) if net else s
            y=uv[:,:,20*j+20:20*j+40]
            e=(p-y).double()
            total=e.square().mean((1,2,3,4));dyn=(e-e.mean(2,keepdim=True)).square().mean((1,2,3,4))
            metrics.extend((j,float(a),float(v)) for a,v in zip(total,dyn))
            h=y if proto=='B' else p
            r=h-b
    m=pd.DataFrame(metrics,columns=['j','mse','dynamic'])
    return dict(mse=m.mse.mean(),dynamic=m.dynamic.mean(),tail=m[m.j>=6].mse.mean(),short=m[m.j==0].mse.mean())

def train(ep,seq,tape,rows,ids,val,val_tape,proto,anchor,kind,regime,seed,steps,horizon,no_action,spatial,wide,budget=0,budget_label=None):
    name=tag(proto,anchor,kind,regime,seed,steps,horizon,no_action,spatial,wide)
    if budget:name+=budget_label or f'-wall{budget:g}'
    if (OUT/(name+'.json')).exists():
        return
    net=network(kind,seed,no_action,spatial)
    opt=torch.optim.AdamW(net.parameters(),lr=.0006)
    rng=np.random.RandomState(42)  # identical file/age schedule across every arm and seed
    frozen=module_hash(ep.n,ep.corr)
    losses=[];curves=[];calls=0;elapsed=0.;peak=0
    thresholds=[budget/4,budget/2,budget] if budget else []
    for it in range(steps):
        idx=rng.choice(len(seq),2,replace=False)
        j0=rng.randint(0,10-horizon)
        begin=duration();ep.calls=0;torch.cuda.reset_peak_memory_stats()
        x=seq[idx,:,:20].cuda().contiguous()
        h=x;r=torch.zeros_like(h)
        if regime!='offline':
            with torch.no_grad():
                for j in range(j0):
                    p,b,s=step(ep,net,anchor,x,h,r,j)
                    h=p;r=p-b
        objectives=[]
        for j in range(j0,j0+horizon):
            if regime=='offline':
                h,r,b,s=cached_input(seq,tape,idx,j,proto)
                p=net.field(h,r,b,s,j)
            else:
                if regime=='stop':
                    h=h.detach();r=r.detach()
                p,b,s=step(ep,net,anchor,x,h,r,j)
            y=seq[idx,:,20*j+20:20*j+40].cuda()
            objectives.append(((p-y)/UNIT).square().mean())
            h=p;r=p-b
        loss=torch.stack(objectives).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),3.,error_if_nonfinite=True)
        opt.step()
        elapsed+=duration()-begin;calls+=ep.calls
        peak=max(peak,torch.cuda.max_memory_allocated())
        losses.append(dict(update=it+1,loss=float(loss),gradient_norm=float(norm),first_block=j0+1,
                           file1=rows[ids[idx[0]]]['file'],file2=rows[ids[idx[1]]]['file']))
        timed_check=thresholds and elapsed>=thresholds[0]
        if timed_check or (not budget and it+1 in {max(1,steps//4),max(1,steps//2),steps}):
            curves.append(dict(update=it+1,**validation(ep,net,proto,anchor,val,val_tape)))
        if timed_check:thresholds.pop(0)
        if budget and elapsed>=budget:break
    if budget and elapsed<budget:raise RuntimeError('Update ceiling reached before matched budget')
    assert frozen==module_hash(ep.n,ep.corr)
    assert all(t.grad is None and not t.requires_grad for m in (ep.n,ep.corr) for t in m.parameters())
    weights=OUT/(name+'.pt')
    torch.save(net.state_dict(),weights)
    dump(OUT/(name+'.json'),dict(name=name,protocol=proto,anchor=anchor,kind=kind,regime=regime,seed=seed,
        steps=it+1,time_budget_seconds=budget,horizon=horizon,no_action=no_action,spatial=spatial,wide=wide,source_indices=ids,
        params=sum(p.numel() for p in net.parameters()),targets=(it+1)*2*horizon,training_native_samples=calls*(5 if anchor=='affine' else 1),
        cache_native_samples=(len(ids)*9*(5 if anchor=='affine' else 1) if anchor!='stack' else None),
        cache_note='One shared offline source tape per reference; B reuses archived stack tape',
        training_seconds=elapsed,peak_MiB=peak/2**20,frozen_hash=frozen,weight_sha=sha(weights),curves=curves))
    pd.DataFrame(losses).to_csv(OUT/(name+'-loss.csv'),index=False)
    print(name,round(elapsed,2),curves[-1],flush=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--anchor',choices=('corr','affine','stack'),default='corr')
    ap.add_argument('--seeds',type=int,nargs='+',default=[42])
    ap.add_argument('--kinds',nargs='+',default=['inverse','direct'])
    ap.add_argument('--regimes',nargs='+',default=['offline','stop','full'])
    ap.add_argument('--steps',type=int,default=48)
    ap.add_argument('--horizon',type=int,default=2)
    ap.add_argument('--no-action',action='store_true')
    ap.add_argument('--spatial',action='store_true')
    ap.add_argument('--wide',action='store_true')
    ap.add_argument('--budget-seconds',type=float,default=0.)
    a=ap.parse_args()
    proto='B' if a.anchor=='stack' else 'A'
    if proto=='B' and a.regimes!=['offline']:raise ValueError('B has no publication-dependent successor here')
    if 'full' in a.regimes and a.anchor!='corr':raise ValueError('Full derivative is verified on CORR only')
    ep=Endpoints()
    ids=list(range(41)) if a.wide else PILOT
    seq,tape,rows=source(proto,a.anchor,ids,ep)
    if proto=='B':
        val,_,val_tape=tapes('selection','B')
    else:
        val,_=cases('selection');val_tape=None
    ref=OUT/f'source-{a.anchor}.json'
    if not ref.exists(): dump(ref,validation(ep,None,proto,a.anchor,val,val_tape))
    for seed in a.seeds:
        for kind in a.kinds:
            for regime in a.regimes:
                train(ep,seq,tape,rows,ids,val,val_tape,proto,a.anchor,kind,regime,seed,a.steps,
                      a.horizon,a.no_action,a.spatial,a.wide,a.budget_seconds)

if __name__=='__main__':main()
