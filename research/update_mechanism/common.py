"""Sufficient statistics of cached issue-time features, in native velocity units."""
from pathlib import Path
import json
import torch
from research.causal_amplitude.source import inputs, columns, package, configure
from research.causal_amplitude.validation import get_model
from research.reset_innovation.common import ROOT, rows, digest, write_json

HERE=Path(__file__).resolve().parent
OUT=HERE/"results"
CACHE=ROOT/".cache/update-mechanism"
CFG=json.loads((HERE/"protocol.json").read_text())
CACHE.mkdir(exist_ok=True)
AGE=["recent","delayed4","delayed8","spread"]
COUNT=["span3","span4","span7","span13"]
SETS=AGE+["prefix_all","prefix4_frozen","joint_recent"]+COUNT+["span4_alt"]

def indices(arm,n):
    """0-based warm pairs strictly before the query. n is their count."""
    if arm=="prefix_all":return list(range(n))
    if arm=="joint_recent":return list(range(max(0,n-4),n))
    if arm=="prefix4_frozen":return list(range(4)) if n>=4 else []
    if arm in AGE:
        if n<12:return []
        if arm=="spread":return [round(i*(n-1)/3) for i in range(4)]
        delay={"recent":0,"delayed4":4,"delayed8":8}[arm]
        return list(range(n-delay-4,n-delay))
    if n<13:return []
    offsets={"span3":[0,6,12],"span4":[0,4,8,12],"span7":list(range(0,13,2)),
             "span13":list(range(13)),"span4_alt":[1,3,9,11]}[arm]
    return [n-13+i for i in offsets]

def design(m,h,b,p,last_error):
    return inputs(h,b,p,last_error,m["spatial"]).double()/m["scale"]

def moments(x,e,w):
    z=torch.cat([x,e-x@w],-1)
    return z.transpose(-1,-2)@z/x.shape[-2]

def fit(g,lam):
    return torch.linalg.solve(g[..., :84,:84]+torch.eye(84,device=g.device,dtype=g.dtype)*lam,
                              g[..., :84,84:])

def improve(g,w):
    """Physical improvement against the common fixed source readout."""
    return ((2*g[...,:84,84:] - g[...,:84,:84]@w)*w).sum((-2,-1))/40

def collect(back,role):
    path=CACHE/f"{back}-{role}.pt"
    if not path.exists():
        m=get_model(back);output={}
        for file,h,b,p,y in package(back,role):
            e=y-p
            x=design(m,h[1:],b[1:],p[1:],e[:-1])
            output[file]=moments(x,columns(e[1:]).double(),m["w"]).cpu()
        torch.save(output,path)
        print("moments",back,role,len(output),sum(len(v) for v in output.values()),flush=True)
    return torch.load(path,map_location="cuda")

def batches(file_stats,arm):
    """Offline validation diagnostics only. Query labels are used exclusively for scoring."""
    out=[]
    for j in range(len(file_stats)):
        ix=indices(arm,j)
        out.append(file_stats[ix].mean(0) if ix else torch.zeros_like(file_stats[j]))
    return torch.stack(out)

def meta_moments(step,g):
    # Per physical channel, four non-overlapping input blocks applied to one support fit.
    gram=[];rhs=[]
    for k in range(2):
        z=step[:,:,k*20:(k+1)*20]
        blocks=CFG["meta_groups"]
        cov=torch.stack([torch.stack([
            (z[:,i:j]*(g[:,i:j,l:r]@z[:,l:r])).sum((1,2))/40 for l,r in blocks
        ],1) for i,j in blocks],1)
        gram.append(cov)
        rhs.append(torch.stack([(z[:,i:j]*g[:,i:j,84+k*20:104+k*20]).sum((1,2))/40
                                for i,j in blocks],1))
    return torch.stack(gram,1),torch.stack(rhs,1)

def scale_step(w,alpha):
    return w*torch.cat([alpha[:,i].repeat_interleave(20).expand(j-i0,40)
                         for i,(i0,j) in enumerate(CFG["meta_groups"])],0)
