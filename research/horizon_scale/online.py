"""An issue spans L autonomous forecast steps; only reveal updates supervision."""
import sys,time,hashlib
import torch
import numpy as np
import pandas as pd
from .train import fit,delta
from .data import OUT,HERE,CFG,DEVICE,get,setup,sync,save_json,read_json,digest,array_hash
from .evaluate import Record,restore

ARMS={'direct0':('direct','M0'),'direct1':('direct','M1'),'single1':('single','M1'),'dy1':('dy','M1')}


class Stream:
    def __init__(self,net,memory,lr,withhold=False,zero_residual=False):
        self.net,self.memory,self.lr=net,memory,lr
        self.withhold=withhold
        self.zero_residual=zero_residual
        self.initial={k:v.detach().clone() for k,v in net.state_dict().items()} if net else {}
        self.reset()

    def reset(self):
        self.mem=self.pending=self.replay=None
        self.k=self.steps=0
        if self.net:self.net.load_state_dict(self.initial)
        self.opt=torch.optim.AdamW(self.net.parameters(),lr=self.lr,weight_decay=.0001) if self.lr else None

    @torch.no_grad()
    def predict(self,h,b):
        if self.pending is not None:raise RuntimeError('unrevealed outstanding issue')
        h,b=h.detach().clone(),b.detach().clone()
        args=()
        if self.memory:
            if self.mem and not self.withhold:
                prev,old_r,source=self.mem
                assert source==self.k-1
                args=(prev,torch.zeros_like(old_r) if self.zero_residual else old_r,h.new_ones(1))
            else:
                zero=torch.zeros_like(b)
                args=(zero,zero,h.new_zeros(1))
        self.pending=(h,b,*args)
        return b+delta(self.net,*self.pending) if self.net else b

    def reveal(self,y):
        if self.pending is None or y.shape!=self.pending[1].shape:raise ValueError('one complete pending forecast required')
        self.replay=(self.pending,(y-self.pending[1]).detach())
        args,r=self.replay
        if self.opt:
            d=delta(self.net,*args)
            self.opt.zero_grad(set_to_none=True)
            ((d-r)/.02).square().mean().backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(),2)
            self.opt.step();self.steps+=1
        self.mem=(self.pending[1],r,self.k)
        self.k+=1;self.pending=None


def epoch_fits():
    selection=read_json(OUT/'selection.json')
    for l in selection['C']:
        tr=get('fit',l,True);va=get('selection',l,True)
        choice=selection['lengths'][str(l)]
        for arm,(kind,mode) in ARMS.items():
            for seed in CFG['seeds']:
                path=OUT/'C'/str(l)/arm/str(seed)
                if not (path/'fit.json').exists():
                    fit(kind,choice['w'],choice['lr'],seed,l,tr,va,path,mode=mode)


def stream_run(data,role,l,arm,seed,lr,tag=None,use_memory=None,zero_residual=False):
    (h,b,y),ids,prev=data
    modelpath=OUT/'C'/str(l)/arm/str(seed)
    net=restore(modelpath) if arm!='Native' else None
    init=read_json(modelpath/'fit.json')['best'] if net else 'Native'
    s=Stream(net,arm.endswith('1'),lr,withhold=use_memory is False,zero_residual=zero_residual)
    rec=Record('online',role,l,tag,seed,ids) if tag else None
    losses=[];costs=[];old_file=None
    for i,(name,re,start,common) in enumerate(ids):
        if name!=old_file:
            s.reset();old_file=name
            assert s.steps==0 and s.mem is s.replay is s.pending is None
        k=s.k
        assert start==k*l
        current=h[i:i+1];base=b[i:i+1]
        if k:
            assert torch.equal(current,y[i-1:i,-1]) and prev[i].item()==i-1
        else:assert prev[i].item()==-1
        sync();tic=time.perf_counter()
        z=s.predict(current,base)
        sync();predict_ms=1000*(time.perf_counter()-tic)
        if rec:
            memory_h=('-' if not (s.memory and not s.withhold and k) else array_hash(s.pending[3].cpu()))
            old_b=('-' if not (s.memory and not s.withhold and k) else array_hash(s.mem[0].cpu()))
            rec.issue([i],base,z,k=k,source=k-1 if s.memory and not s.withhold and k else -1,old_b=old_b,old_r=memory_h,
                      h=array_hash(current.cpu()),state=init+'/'+name+'/'+str(s.steps),
                      seen_frames=k*l,elapsed_time=k*l*.02,updates_at_issue=s.steps)
        # Scorer sees the complete Y only after saving z, before reveal.
        truth=y[i:i+1]
        if rec:rec.score(truth,base,z)
        losses.append((name,(truth.double()-z.double()).square().mean().item()))
        sync();tic=time.perf_counter();s.reveal(truth);sync()
        costs.append((name,k,predict_ms,1000*(time.perf_counter()-tic)))
        if rec:rec.rows[-1].update(updates_after=s.steps,revealed_frames=(k+1)*l,label=array_hash(s.replay[1].cpu()))
    if rec:
        rec.finish()
        pd.DataFrame(costs,columns=['file','k','predict_ms','reveal_ms']).to_csv(rec.folder/(str(seed)+'-cost.csv.gz'),index=False)
    return pd.DataFrame(losses,columns=['file','mse']).groupby('file').mse.mean().mean()


def tune():
    selection=read_json(OUT/'selection.json');logs=[];choices={}
    for l in selection['C']:
        val=get('selection',l,True)
        for lr in (1e-5,1e-4):
            for arm in ('direct1','dy1'):
                score=stream_run(val,'selection',l,arm,42,lr)
                logs.append(dict(L=l,arm=arm,lr=lr,mse=score))
        t=pd.DataFrame(logs)
        choices[str(l)]=float(t[t.L==l].groupby('lr').mse.mean().idxmin())
    pd.DataFrame(logs).to_csv(OUT/'online-tune.csv',index=False)
    save_json(OUT/'C-lock.json',dict(learning_rates=choices,selection=digest(OUT/'selection.json'),
        weights={str(p.relative_to(OUT)):digest(p) for p in (OUT/'C').rglob('best.pt')}))


def assess(role="assessment"):
    lock=read_json(OUT/'C-lock.json')
    for p,sha in lock['weights'].items():assert digest(OUT/p)==sha
    for l in read_json(OUT/'selection.json')['C']:
        data=get(role,l,True)
        stream_run(data,role,l,'Native',0,0,'Native')
        for seed in CFG['seeds']:
            for arm in ARMS:
                for adapt in ([False,True] if arm.startswith('direct') else [True]):
                    tag=arm+('A1' if adapt else 'A0')
                    score=stream_run(data,role,l,arm,seed,lock['learning_rates'][str(l)] if adapt else 0,tag)
                    print('C',l,seed,tag,score,flush=True)


if __name__=='__main__':
    setup()
    {'train':epoch_fits,'tune':tune,'assess':assess}[sys.argv[1]](*sys.argv[2:])
