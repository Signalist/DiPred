"""Frozen map, legal issue conditions and compact physical representations."""
from pathlib import Path
import torch
import numpy as np
import pandas as pd
from research.feedback_components import common as fc
from research.feedback_components.score import History
from research.feedback_components.metrics import metrics,PARTS,SPEC
from research.feedback_components.common import w,SEEDS,BANDS,predict_increment

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
CACHE=w.CACHE.parent/'identified-state'
ROLES=fc.ROLES+('confirm',)
SCALE=.02


def feature(args,ref):
    h,b,mb,mr,valid,clock=args
    b=w.flat(b);f=w.flat(ref)
    last=h[:,:,-1];avg=h.mean(2);bavg=b.mean(2);favg=f.mean(2)
    rb=fc.mean(mr)[:,0,:,0];ob=fc.mean(mb)[:,0,:,0]
    v=valid[:,None,None,None];t=clock[:,1,None,None,None].expand_as(last[:,:1])
    x=torch.cat([avg,last-avg,bavg-avg,favg-bavg,b[:,:,-1]-last,
                 rb,torch.where(v,ob+rb-avg,0.),v.float().expand_as(t)*SCALE,t*.001],1)/SCALE
    u=torch.arange(1,201,device=h.device)/200
    temporal=torch.cat([(b-bavg[:,:,None]).mean((-1,-2))/SCALE,(f-b).mean((-1,-2))/SCALE,
                        u[None,None].expand(len(b),-1,-1),u.square()[None,None].expand(len(b),-1,-1)],1)
    return x,temporal


class Panel:
    def __init__(self,role,seed,src=None):
        if src is None:src=fc.stream(role)
        (self.h,self.b,self.y),self.ids,_,self.t=src
        self.names=list(dict.fromkeys(r[0] for r in self.ids))
        self.pairs=[(i-1,i) for i,r in enumerate(self.ids) if r[2]>0]
        self.base=[];self.ref=[];self.x=[];self.tm=[]
        c0=w.old_model('direct0',seed);m=fc.chosen('map',seed)
        with torch.no_grad():
            for i,(name,_,s,_) in enumerate(self.ids):
                if not s:hist=History()
                args=hist.begin(self.h[i:i+1],self.b[i:i+1],float(self.t[i]))
                raw=self.b[i:i+1]+w.old_delta(c0,*args[:2])
                ref=raw+predict_increment(m,*args);x,t=feature(args,ref)
                for buf,v in [(self.base,raw),(self.ref,ref),(self.x,x),(self.tm,t)]:buf.append(v)
                hist.reveal(self.y[i:i+1])
        self.base,self.ref,self.x,self.tm=map(torch.cat,[self.base,self.ref,self.x,self.tm])
        self.e=(w.flat(self.y)-w.flat(self.ref)).transpose(1,2).flatten(2)/SCALE
        self.f=w.flat(self.ref).transpose(1,2).flatten(2)
    def items(self,i):
        return self.x[i],self.tm[i],self.f[i]
    def balanced(self,v):
        return pd.Series(v,index=[r[0] for r in self.ids]).groupby(level=0).mean().mean()
