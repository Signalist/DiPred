"""Register real start times and construct one deterministic maximal path per origin."""
import sys,time
from pathlib import Path
import numpy as np
import torch
from research.revealed_residual import data as old
from research.residual_mechanism.panels import array_hash
from research.structured_residual.core import Native
from research.dy_residual.data import read_json,save_json,digest
from research.residual_mechanism.train import setup,sync,DEVICE
HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
CACHE=HERE.parents[1]/'.cache/horizon-scale'
CFG=read_json(HERE/'protocol.json')


def origins(n,l,stream=False):
    if stream or l==20:
        return list(range(0,n-l//20,l//20))
    return [s//20 for s in CFG['registered_starts'] if s//20+l//20<n]


@torch.no_grad()
def build(role):
    if role=='assessment':
        assert (OUT/'A-choice.json').exists()
    net=Native(device=DEVICE);records=[]
    sums=torch.zeros(2,dtype=torch.float64);sq=sums.clone();count=0
    CACHE.mkdir(exist_ok=True,parents=True)
    for r in old.rows(role):
        x,first=old.load(r)
        t0=r['issues'][0]['issue_time']-19*.02
        lengths={}
        for l in CFG['lengths']:
            ks=set(origins(len(x),l))|set(origins(len(x),l,True))
            for k in ks:lengths[k]=max(lengths.get(k,0),l//20)
        paths={k:[first[k]] for k in lengths}
        tic=time.perf_counter()
        for j in range(1,max(lengths.values())):
            ids=[k for k in lengths if j<lengths[k]]
            for group in np.array_split(ids,max(1,(len(ids)+7)//8)):
                bs=net(torch.stack([paths[k][-1] for k in group]).to(DEVICE)).cpu()
                for k,b in zip(group,bs):paths[k].append(b)
        paths={k:torch.stack(v) for k,v in paths.items()}
        p=CACHE/(r['file']+'.pt');torch.save((x,paths),p)
        q=x.double();sums+=q.sum((0,2,3,4));sq+=q.square().sum((0,2,3,4));count+=x.numel()//2
        records.append(dict(file=r['file'],group=r['group'],fingerprint=r['fingerprint'],frames=r['frames'],blocks=len(x),
            sha=digest(p),source=r['cache_sha256'],t0=t0,seconds=time.perf_counter()-tic,
            origins=[dict(k=k,issue=r['issues'][k]['issue_time'],dt=(r['issues'][k]['reveal_time']-r['issues'][k]['issue_time'])/20,
                h=array_hash(x[k]),b=array_hash(v),length=len(v)*20) for k,v in paths.items()]))
    save_json(OUT/(role+'-cache.json'),dict(files=records,native=net.provenance()))
    if role=='fit':
        mean=sums/count
        save_json(OUT/'norm.json',dict(mean=mean.tolist(),sd=(sq/count-mean.square()).sqrt().tolist(),pixels=count,files=len(records)))
    print(role,len(records),flush=True)


def files(role):return read_json(OUT/(role+'-cache.json'))['files']


def get(role,l,stream=False,limit=None):
    """Tensor axes batch, block, channel, within-block time, height, width."""
    hs=[];bs=[];ys=[];mem=[];ids=[]
    for r in (sorted(files(role),key=lambda a:a["fingerprint"])[:limit] if limit else files(role)):
        p=CACHE/(r['file']+'.pt')
        x,paths=torch.load(p,map_location='cpu')
        if stream and role=="external":paths.update(torch.load(CACHE/"external-stream"/(r["file"]+".pt")))
        ks=origins(len(x),l,stream)
        for i,k in enumerate(ks):
            h=x[k];b=paths[k][:l//20];y=x[k+1:k+1+l//20]
            hs.append(h);bs.append(b);ys.append(y)
            if stream:mem.append(len(ids)-1 if i else -1)
            ids.append((r['file'],r['group'],int(k*20),k in origins(len(x),600)))
    return tuple(torch.stack(v).to(DEVICE) for v in (hs,bs,ys)),ids,torch.tensor(mem,device=DEVICE,dtype=torch.long)


if __name__=='__main__':
    setup()
    for role in sys.argv[1:]:build(role)
