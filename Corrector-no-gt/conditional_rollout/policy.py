"""Selective closed-loop phase, radius and background updates in a source-estimated wake plane."""
import copy
import json
import numpy as np
import torch
from .data import OUT,WEIGHTS,array,dataset,save
from .memory import WakeMemory,load_bank,flatten,unflatten,phases

def stage(t):
    return sum(t>=v for v in (20,80,200,400))

def index_memory(m,ids):
    sub=copy.copy(m)
    for k,v in vars(m).items():
        if isinstance(v,torch.Tensor) and v.ndim and v.shape[0]==len(m.x):
            setattr(sub,k,v[ids])
    return sub

class Memory(WakeMemory):
    def __init__(self,x,bank,cal,exclude=None):
        super().__init__(x,bank,exclude,cal['mix'])
        self.initial_axis=self.project(flatten(x)/self.speed[:,None,None]).mean(2)
        self.initial_axis=self.initial_axis/self.initial_axis.norm(dim=-1,keepdim=True).clamp_min(.08)
        self.cal=cal
        self.damping=torch.tensor(cal['damping'],device=x.device,dtype=x.dtype)
        # Calibrate the support cutoff using only whole-record leave-out source prefixes.
        self.support=((cal['cutoff']*1.25-self.misfit)/(.25*cal['cutoff'])).clamp(0,1)
    def gamma(self,t):
        return self.damping[min(t//20,len(self.damping)-1)]
    def alone(self,t):
        return self.ref+self.gamma(t)*self.combine(self.radius[:,:,None,None]*self.clock(t))
    def signals(self,b,h,t,variant):
        z=self.project(flatten(b)/self.speed[:,None,None]); radius=z.norm(dim=-1,keepdim=True)
        native_axis=z/radius.clamp_min(.06)
        axis=self.clock(t)
        if variant=='hold':
            axis=self.initial_axis[:,:,None].expand_as(axis)
        elif variant=='reverse':
            axis=axis.flip(2)
        elif variant=='shuffle':
            axis=axis[:,:,[7,14,1,18,5,12,3,16,9,0,17,4,13,8,19,2,11,6,15,10]]
        elif variant=='reset' and t:
            state=self.project(flatten(h)/self.speed[:,None,None]);last=phases(state[:,:,-1:])
            angle=last+self.rate[:,:,None]*torch.arange(1,21,device=b.device)
            axis=torch.stack([angle.cos(),angle.sin()],-1)
        wave=self.combine(z)
        complement=b-wave
        bg=self.ref-complement.mean(2,keepdim=True)
        noise=complement-complement.mean(2,keepdim=True)
        target_radius=self.gamma(t)*self.radius[:,:,None,None]
        radial=self.combine((target_radius-radius)*native_axis)
        angular=self.combine(target_radius*(axis-native_axis))
        if variant=='block':
            angular=angular.mean(2,keepdim=True)
        if variant=='locked':
            angular=angular-angular.mean(2,keepdim=True)
        if variant=='fullspace':
            bg=self.ref-b.mean(2,keepdim=True)
            noise=b-b.mean(2,keepdim=True)
        agree=((native_axis*axis).sum(-1).mean(2)*self.w).sum(1)
        size=(radius.mean((2,3))*self.w).sum(1)
        features=torch.stack([torch.ones_like(size),(self.misfit/.15-1).clamp(-1,2),
                              (1-agree).clamp(0,2),(size/1.4-1).clamp(-1,2)],1)
        return (bg,noise,radial,angular),features

def calibration():
    rows=dataset('fit');bank=load_bank(); mixes=[0,.25,.5,1.]
    norm=[]; numer=[];denom=[];thresholds=[]
    with torch.no_grad():
        for j in range(0,len(rows),8):
            q=rows[j:j+8];x=array(q,'x');y=array(q,'y');names=[r['file'] for r in q]
            errs=[];xy=[];xx=[]
            for a in mixes:
                m=WakeMemory(x,bank,names,a)
                parts=[];left=[];right=[]
                for t in range(0,1200,20):
                    wave=m.standalone(t)-m.ref
                    actual=y[:,:,t:t+20]-m.ref
                    axes=(1,2,3,4); scale=m.speed.square()
                    parts.append(((wave-actual).square().mean(axes)/scale).cpu())
                    left.append(((wave*actual).mean(axes)/scale).cpu());right.append((wave.square().mean(axes)/scale).cpu())
                errs.append(torch.stack(parts,1));xy.append(torch.stack(left,1));xx.append(torch.stack(right,1))
            thresholds.extend(m.misfit.tolist())
            norm.append(torch.stack(errs,2));numer.append(torch.stack(xy,2));denom.append(torch.stack(xx,2))
    scores=torch.cat(norm).mean(0); choice=int(scores[:10].mean(0).argmin())
    xy=torch.cat(numer).mean(0)[:,choice];xx=torch.cat(denom).mean(0)[:,choice]
    smooth=[]
    for t in range(len(xy)):
        lo,hi=max(0,t-2),t+3
        smooth.append(float((xy[lo:hi].sum()/xx[lo:hi].sum()).clamp(0,1.25)))
    cfg=dict(mix=mixes[choice],damping=smooth,cutoff=float(np.max(thresholds)),
             source_mixes=mixes,source_risks=scores[:10].mean(0).tolist())
    save(WEIGHTS/'clock.json',cfg)
    return cfg

def parameters():
    k=torch.zeros(5,4,4,device='cuda')
    k[:,:,0]=torch.tensor([.15,-.1,.2,.35],device='cuda')
    return k

def deploy(m,b,h,t,k,variant='ordered',setting='state',guard=True,detail=False):
    fields,features=m.signals(b,h,t,variant)
    stage_id=0 if setting=='fixed' else stage(t)
    if setting=='state':
        gain=features@k[stage_id].T
    else:
        gain=k[stage_id,:,0].expand(len(b),-1)
    gain=gain.clamp(-1,1)
    if guard:
        gain=gain*m.support[:,None]
    if variant=='noangle':
        gain=gain*gain.new_tensor([1,1,1,0])
    if variant=='onlyangle':
        gain=gain*gain.new_tensor([0,0,0,1])
    effect=[a*g[:,None,None,None,None] for a,g in zip(fields,gain.unbind(1))]
    c=b+effect[0]+effect[1]+effect[2]
    if variant=='blend':
        v=b+gain[:,3,None,None,None,None]*(m.alone(t)-b)
    elif variant=='signminus':
        v=c-effect[3]
    else:
        v=c+effect[3]
    return (v,c,effect[3],gain) if detail else v

if __name__=='__main__':
    print(calibration(),flush=True)
