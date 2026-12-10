"""Make a deterministic file split for independent direction and coefficient estimation."""
import json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from issued import HERE as SOURCE,bundle
from spatial_cycle import center_net
from fit_state import device

HERE=Path(__file__).resolve().parent
TRAIN=('fit','sim_fit','train')
VAL=('source_selection','sim_validation','valid')
ROLES=TRAIN+VAL


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def file_weights(rows):
    t=pd.DataFrame(rows)
    v=1/(t.groupby(['domain','file']).origin.transform('size')*t.groupby('domain').file.transform('nunique'))
    return (v/v.sum()).to_numpy()


def hold_files(meta):
    t=pd.DataFrame(meta)
    chosen=set()
    for domain,g in t.groupby('domain'):
        files=sorted(set(g.file),key=lambda f:hashlib.sha256(('plaus-v1/'+domain+'/'+f).encode()).hexdigest())
        n=max(1,min(len(files)-1,round(len(files)*.20)))
        chosen.update((domain,f) for f in files[:n])
    return np.array([(r['domain'],r['file']) in chosen for r in meta])


def neighbors(meta,x):
    spread=x.std(2).square().mean((1,2,3)).clamp_min(1e-14).log().cpu().numpy()
    ix=np.arange(len(meta));out=[]
    for i,r in enumerate(meta):
        domain=np.array([s['domain']==r['domain'] for s in meta])
        far=np.array([s['file']==r['file'] and abs(s['origin']-r['origin'])>=20 for s in meta])
        if (domain&far).any():ok=domain&far
        else:ok=domain&np.array([s['file']!=r['file'] for s in meta])
        if not ok.any():ok=domain&(ix!=i)
        assert ok.any()
        out.append(int(np.where(ok,abs(spread-spread[i]),np.inf).argmin()))
    return torch.tensor(out,device=x.device)


@torch.no_grad()
def data():
    center=center_net('signed');sets={k:{} for k in ('direction','calibration','validation')};ids={}
    for r in ROLES:
        loaded=bundle(r);x,bank,y=[v.cuda() for v in loaded['data']];rows=loaded['rows']
        c=torch.cat([center(a,b) for a,b in zip(x.split(8),bank.split(8))])
        mask=hold_files(rows) if r in TRAIN else None
        parts={'direction':~mask,'calibration':mask} if mask is not None else {'validation':np.ones(len(rows),dtype=bool)}
        for name,keep in parts.items():
            ind=np.flatnonzero(keep);m=[rows[j] for j in ind]
            xx,bb,cc,yy=[q[ind] for q in (x,bank,c,y)]
            sets[name][r]=dict(x=xx,bank=bb,c=cc,y=yy,rows=m,prob=file_weights(m),wrong=neighbors(m,xx))
            ids[name+'/'+r]=dict(files=sorted({z['domain']+'/'+z['file'] for z in m}),windows=len(m),
                origin_digest=hashlib.sha256(json.dumps(m,sort_keys=True).encode()).hexdigest(),upstream=sha(SOURCE/(r+'_identity.json')))
    assert all(not(set(ids['direction/'+r]['files'])&set(ids['calibration/'+r]['files'])) for r in TRAIN)
    for name in ('direction','calibration','validation'):
        for r,d in sets[name].items():
            ff=(d['bank'][:,:,0]-d['y']).square().flatten(1).mean(1).cpu().numpy()
            tab=pd.DataFrame(d['rows']).assign(ff=ff)
            d['ffdomain']=tab.groupby(['domain','file']).ff.mean().groupby('domain').mean().to_dict()
    scales={}
    for r in TRAIN:
        scales.update(sets['direction'][r]['ffdomain'])
    for side in sets.values():
        for d in side.values():
            d['scale']=torch.tensor([scales[z['domain']] for z in d['rows']],device='cuda',dtype=torch.float32)
    p=HERE/'source_split.json'
    if p.exists():assert json.loads(p.read_text())==ids
    else:p.write_text(json.dumps(ids,indent=2)+'\n')
    return sets


def batch(ds,idx):
    return tuple(ds[k][idx] for k in ('x','bank','c','y','scale'))+(ds['y'][ds['wrong'][idx]],)


def sample(sets,i,indices):
    each=[batch(sets[r],indices[r][i]) for r in TRAIN]
    return tuple(torch.cat(z) for z in zip(*each))
