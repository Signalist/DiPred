import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from research.reset_innovation.common import ROOT,configure,rows,layout,field,fingerprint,write_json,digest

HERE=Path(__file__).resolve().parent
OUT=HERE/"results"
CACHE=ROOT/".cache/realized-gain"
CFG=json.loads((HERE/"config.json").read_text())

def context(h):
    # Native observed velocities, no metadata. Six descriptors for each channel.
    h=h[0].double()
    vals=[h.mean((1,2,3)),h.std((1,2,3)),h[:,-1].mean((1,2)),
        h.diff(dim=1).square().mean((1,2,3)).sqrt(),h.diff(dim=2).square().mean((1,2,3)).sqrt(),
        h.diff(dim=3).square().mean((1,2,3)).sqrt()]
    return torch.stack(vals).flatten().cpu().numpy()

def issue_moments(p):
    delta=p[1:].double()-p[:1].double()
    v=delta.flatten(1)
    return delta,(v@v.T/v.shape[1]).cpu().numpy()

def reveal_moments(p,delta,y):
    e=y.double()-p[:1].double()
    a=2*(delta*e).flatten(1).mean(1)
    return a.cpu().numpy(),float(e.square().mean())

def loss(base,a,q,w):
    return base-np.sum(a*w,axis=-1)+np.einsum("...i,...ij,...j->...",w,q,w)

def best(a,q):
    """Exact two-dimensional simplex quadratic, checking face interiors and edges."""
    vs=np.array([[0.,0.],[1.,0.],[0.,1.]])
    candidates=list(vs)
    for i,j in [(0,1),(0,2),(1,2)]:
        x=vs[i];d=vs[j]-x
        t=(d@(a-2*q@x))/max(2*d@q@d,1e-30)
        candidates.append(x+np.clip(t,0,1)*d)
    x=np.linalg.lstsq(2*q,a,rcond=1e-12)[0]
    if x.min()>=0 and x.sum()<=1:candidates.append(x)
    return min(candidates,key=lambda w:loss(0,a,q,w)).copy()

def unpack(d):
    a=d[["a1","a2"]].values
    q=d[["q11","q12","q12","q22"]].values.reshape(-1,2,2)
    return d.base.values,a,q

def receipt(arr):
    return hashlib.sha256(np.ascontiguousarray(arr)).hexdigest()
