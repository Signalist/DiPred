"""On-policy residual decoding with initial-state and prior-error interventions."""
import sys

import h5py
import pandas as pd
import torch
from reliability.backbone import configure
from .conditional import invert
from .data import OUT, RAW, Native, field
from .evaluation import Forecast, SEEDS, origins
from .screen import MODELS
from .spectral import coefficient, frequencies, partition, transform

VARIANTS=("current","anchor","prior","complete","mean")
PROTOCOLS=("unobserved","lttta")


def features(kind,initial,h,short,prev,intervention=None):
    anchor=h[:,:,-1:]
    parts=[transform(h[:,:,:-1]-anchor),transform(short-anchor)]
    if kind in ("anchor","complete","mean"):
        parts.append(transform(initial-anchor))
    if kind in ("prior","complete","mean","prior_mean","prior_scrambled"):
        if intervention=="shuffle":
            prev=prev[:,:,(torch.arange(20,device=h.device)*7+3)%20]
        if intervention=="mask": prev=torch.zeros_like(prev)
        if kind in ("mean","prior_mean"): prev=prev.mean(2,keepdim=True)
        parts.append(transform(prev))
    return torch.cat(parts,2)


def step(ck,kind,initial,h,short,prev,intervention=None):
    return short+invert(features(kind,initial,h,short,prev,intervention) @ ck,short)


class Episode:
    """Issue/reveal order is enforced, and the two protocols have separate weights."""
    def __init__(self,name,protocol,seed,native,intervention=None):
        self.kind=name[len("episode_"):]
        trained_protocol=protocol
        if self.kind=="current_cross":
            self.kind="current"
            trained_protocol="lttta" if protocol=="unobserved" else "unobserved"
        if self.kind in ("complete_mask","complete_shuffle"):
            self.kind,intervention=self.kind.split("_")
        self.pooled=self.kind.startswith("pooled_")
        self.protocol=protocol
        self.base=Forecast("simple" if self.kind=="plain" else "conditioned",seed,native)
        ck=torch.load(MODELS/f"episode-{trained_protocol}-{self.kind}-{seed}.pt",map_location="cuda")
        self.weights=[v[partition("shell","cuda")] for v in ck]
        if self.pooled:
            self.kind=self.kind[len("pooled_"):]
        if self.kind=="plain": self.kind="current"
        self.intervention=intervention

    def reset(self,h):
        self.initial=h
        self.prev=None
        self.j=0
        self.pending=None

    def issue(self,h):
        if self.pending is not None or self.j>=9:
            raise RuntimeError("Issue/reveal sequence exhausted or awaiting a measurement")
        short,b=self.base.issue(h)
        p=short if self.j==0 else step(self.weights[0 if self.pooled else self.j-1],self.kind,self.initial,h,short,self.prev,self.intervention)
        self.j+=1
        if self.protocol=="unobserved": self.prev=p-b
        else: self.pending=short
        return p,b

    def reveal(self,y):
        if self.protocol!="lttta" or self.pending is None:
            raise RuntimeError("No measured window may be consumed here")
        self.prev=y-self.pending
        self.pending=None


def training_fields():
    ids=origins("fit")
    arrays=[]
    for m in ids:
        with h5py.File(RAW/m["file"]) as src: arrays.append(field(src,m["start"],200))
    return torch.stack(arrays).cuda()


def reference(net,h):
    outputs=[net.issue(x.contiguous()) for x in h.split(8)]
    return tuple(torch.cat(parts) for parts in zip(*outputs))


def fit_step(kind,x0,h,s,prev,y,group):
    gram=[None]*4
    mul=1+(~frequencies(h.device)[3]).double()
    for ids in torch.arange(len(h)).split(12):
        a=features(kind,x0[ids],h[ids],s[ids],prev[ids])
        z=torch.cat([a,transform(y[ids]-s[ids])],2)
        for j in range(4):
            m=group==j
            v=(z[m].cdouble()*mul[m,None,None].sqrt()).flatten(0,1)
            if gram[j] is None: gram[j]=v.mH@v
            else: gram[j].addmm_(v.mH,v)
    g=torch.stack(gram)
    return coefficient(g[:,:-40,:-40],g[:,:-40,-40:],None,.05,0,"predictable").cfloat()


@torch.no_grad()
def train(seed,raw):
    blocks=[h.contiguous() for h in raw.split(20,2)]
    x0=blocks[0]
    net=Forecast("conditioned",seed,Native())
    source=[reference(net,h) for h in blocks[:-1]]
    group=partition("shell","cuda")
    scores=[]
    for protocol in PROTOCOLS:
        for kind in VARIANTS:
            path=MODELS/f"episode-{protocol}-{kind}-{seed}.pt"
            h=x0
            weights=[]
            for j,y in enumerate(blocks[1:]):
                s,b=source[j] if j==0 or protocol=="lttta" else reference(net,h)
                if j==0: p=s
                else:
                    w=fit_step(kind,x0,h,s,prev,y,group)
                    weights.append(w.cpu())
                    w=w[group]
                    p=torch.cat([step(w,kind,x,hx,ss,pv) for x,hx,ss,pv in
                                 zip(*(a.split(8) for a in (x0,h,s,prev)))])
                scores.append(dict(protocol=protocol,seed=seed,kind=kind,block=j+1,mse=float((p-y).square().mean())))
                if protocol=="unobserved": h,prev=p,p-b
                else: h,prev=y,y-s
            torch.save(weights,path)
            pd.DataFrame(scores).to_csv(OUT/f"episode-fit-{seed}.csv",index=False)
            print(protocol,kind,seed,flush=True)


if __name__=="__main__":
    configure()
    raw=training_fields()
    for seed in map(int,sys.argv[1:]): train(seed,raw)
