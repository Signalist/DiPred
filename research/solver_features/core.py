"""Local convolutional features and a differentiable source-centered ridge readout."""
import json
from pathlib import Path
import torch
from torch import nn
from research.update_mechanism.common import design,package,get_model,columns,configure
from research.reset_innovation.common import ROOT, rows, write_json, digest

HERE=Path(__file__).resolve().parent
OUT=HERE/"results"
CACHE=ROOT/".cache/solver-features"
CACHE.mkdir(exist_ok=True)
CFG=json.loads((HERE/"config.json").read_text())

def descriptor(x):
    return torch.cat([x.mean(-2),x.square().mean(-2).sqrt()],-1)

def data(back,role):
    base=get_model(back)
    files=[]
    for name,h,b,p,y in package(back,role):
        e=y-p
        x=design(base,h[1:],b[1:],p[1:],e[:-1]).float()
        files.append((name,x,columns(e[1:]).float()))
    return files

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        d=CFG["width"]
        self.mix=nn.Conv2d(84,d,1)
        self.local=nn.Conv2d(d,d,3,padding=1,padding_mode="replicate")
        self.w0=nn.Parameter(torch.zeros(d,40))

    def forward(self,x):
        z=x.transpose(-1,-2).reshape(-1,84,32,64)
        local=torch.tanh(self.mix(z))
        z=torch.tanh(local+self.local(local))
        return z.flatten(2).transpose(1,2).reshape(*x.shape[:-2],2048,-1)

def gram(phi,y):
    return phi.transpose(-1,-2)@phi/phi.shape[-2],phi.transpose(-1,-2)@y/phi.shape[-2]

def solve(g,c,w,lam):
    eye=torch.eye(len(w),device=w.device,dtype=w.dtype)
    return w+torch.linalg.solve(g+lam*eye,c-g@w)

def direct_step(g,c,w):
    # Ordinary batch gradient on the very same support loss, starting at the same source head.
    return w+(c-g@w)/(torch.linalg.matrix_norm(g,ord="fro",dim=(-2,-1))[...,None,None]+CFG["ridge"])

def recent(n):
    return list(range(max(0,n-4),n))

def pick(n,desc,q):
    if n<12:return {k:[] for k in ("recent","spread","similar","stratified","middle")}
    bins=torch.tensor_split(torch.arange(n,device=q.device),4)
    distance=(desc-q).square().mean(-1)
    return dict(recent=recent(n),spread=[round(i*(n-1)/3) for i in range(4)],
        similar=distance.argsort(stable=True)[:4].tolist(),
        stratified=[int(b[distance[b].argmin()]) for b in bins],
        middle=[int(b[(len(b)-1)//2]) for b in bins])
