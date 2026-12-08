"""Extend the previous SimpleRes and patch fits under the new study's matched budget."""
import sys,time
import numpy as np
import torch
from torch import nn
from research.protocol180.models import Zero
from .common import *

class Extended(Zero):
    def __init__(self,task,kind,seed):
        self.task,self.kind=task,kind
        self.parent=parent_model(task,'patch' if kind=='patch' else ('simple_open' if task=='A' else 'simple'),seed)
        self.net=self.parent.net
        if task=='A' and kind=='anchor':
            old=self.net.old.net[0]
            expanded=nn.Conv3d(6,old.out_channels,3,padding=1).to(old.weight)
            with torch.no_grad():
                expanded.weight.zero_();expanded.weight[:,:4].copy_(old.weight);expanded.bias.copy_(old.bias)
            self.net.old.net[0]=expanded
        self.lr=0.;self.initial=None

    def delta(self,h,b,anchor,state,k):
        if self.task=='A' and self.kind=='anchor':
            mean,sd=self.net.mean[:,0],self.net.sd[:,0]
            inputs=torch.cat([(v-mean)/sd for v in (h,b,anchor)],dim=1)
            return .02*self.net.old.net(inputs)
        return self.parent.delta(h,b,anchor,state,k)

    def reset(self):
        if self.lr:
            self.net.load_state_dict(self.initial)
            self.opt=torch.optim.AdamW(self.net.parameters(),lr=self.lr)

    def update(self,h,b,anchor,state,k,y,z):
        if self.lr:
            with torch.enable_grad():
                loss=(self.delta(h,b,anchor,state,k)-(y-b)).square().mean()/.0004
                self.opt.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(),2.)
                self.opt.step()

@torch.no_grad()
def bank(task,stage):
    rows,initial,targets=data(stage);native=Native();hs=[];bs=[];ys=[];anchors=[];weights=[]
    scales=training_scales(task,stage)
    for i,r in enumerate(rows):
        anchor=initial[i:i+1];h=anchor
        for k in range(9):
            b=native(h);y=targets[i:i+1,k]
            hs.append(h);bs.append(b);ys.append(y);anchors.append(anchor);weights.append(1/scales[r['domain']])
            h=b if task=='A' else y
    return [torch.cat(v) for v in (hs,bs,ys,anchors)]+[initial.new_tensor(weights)],native.calls

def fit(task,kind,seed,train,inner,calls):
    setup(seed);rng=np.random.default_rng(seed)
    start=time.perf_counter();torch.cuda.reset_peak_memory_stats()
    net=Extended(task,kind,seed);folder=RESULTS/'baseline'/task/kind/str(seed);folder.mkdir(parents=True,exist_ok=True)
    opt=torch.optim.AdamW(net.net.parameters(),lr=.0002 if kind!='patch' else .000075)
    curve=[];best=float('inf')
    def loss(values,idx):
        h,b,y,a,w=[v[idx] for v in values]
        z=b+net.delta(h,b,a,None,0)
        return ((z-y).square().mean((1,2,3,4))*w).mean()
    for epoch in range(73):
        train_loss=[]
        if epoch:
            for ix in np.array_split(rng.permutation(len(train[0])),27):
                l=loss(train,ix);opt.zero_grad(set_to_none=True);l.backward()
                torch.nn.utils.clip_grad_norm_(net.net.parameters(),2.);opt.step();train_loss.append(l.item())
        if epoch%12==0:
            with torch.no_grad():
                inner_loss=np.average([loss(inner,ix).item() for ix in np.array_split(np.arange(len(inner[0])),9)])
            curve.append(dict(epoch=epoch,inner=float(inner_loss),train=np.mean(train_loss) if train_loss else None))
            if inner_loss<best:
                best=inner_loss;torch.save(net.net.state_dict(),folder/'model.pt')
    torch.cuda.synchronize()
    save(folder/'fit.json',dict(curve=curve,seed=seed,seconds=time.perf_counter()-start,
         peak_mib=torch.cuda.max_memory_allocated()/2**20,train_blocks=72*len(train[0]),
         bank_native_calls=calls,updates=72*27,inherited_epochs=36,weight=digest(folder/'model.pt')))
    print(task,kind,seed,curve[-1],flush=True)

def run():
    for task,kinds in [('A',['anchor','simple']),('B',['patch','simple'])]:
        train,n=bank(task,'train');inner,m=bank(task,'inner')
        for kind in kinds:
            for seed in SEEDS:
                out=RESULTS/'baseline'/task/kind/str(seed)/'fit.json'
                if out.exists():continue
                fit(task,kind,seed,train,inner,n+m)
        del train,inner
if __name__=='__main__':run()
