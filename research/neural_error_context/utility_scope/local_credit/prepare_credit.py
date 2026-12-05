"""Compute source sufficient statistics or authorized four previously opened development panels."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path
import pandas as pd
import torch
from local_credit_model import HERE,SCOPE,V5,CHANNELS,LIB,Library,tiles,perpendicular,features,file_hash
from dataset_v5 import iterdata
from fit_state import device
from seven_bank import ROLES,identity
CACHE=Path(os.getenv('DIPRED_LOCAL_CREDIT','/tmp/dipred-local-credit-v1'))
DEV=('well_confirmation','well_replication','seoul','convection')

def stream(role):
    if role in ROLES:yield from iterdata(role);return
    if role not in DEV:raise ValueError(role)
    # Read only post-freeze, already released local arrays, after verifying the recorded physical-file SHA.
    case_root=Path(os.environ.get('DIPRED_UTILITY_SCOPE_CACHE','/tmp/dipred-utility-scope-cohorts'))
    published=pd.read_csv(SCOPE/f'{role}_point.csv.gz',usecols=['group','file','origin','rate','arm','lead','domain'])
    meta=published[(published.arm=='native')&(published.lead==1)]
    if role=='seoul':paths=[case_root/'seoul/issued.pt']
    else:paths=sorted((case_root/('rayleigh_benard' if role=='convection' else role)).glob('[0-9][0-9][0-9].pt'))
    assert len(paths)==meta.file.nunique()
    for path in paths:
        receipt=json.loads(path.with_suffix('.json').read_text())
        assert file_hash(path)==receipt['cache_sha']
        key=receipt['file'] if role!='seoul' else meta.file.iloc[0]
        rows=meta[meta.file==key].drop(columns=['arm','lead']).to_dict('records')
        raw=torch.load(path,map_location='cpu');assert len(rows)==len(raw['x'])
        yield raw,rows

def intervals(e,p):
    n=e.shape[-1];g=(p@p.transpose(-1,-2))/n;a=(e*p).mean(-1);return g,a

def oracle(e,p):
    err=e.square().mean(-1).squeeze(2)
    g,a=intervals(e,p)
    values={}
    for name,idx in LIB.items():
        mat=g[:,:,idx,:][:,:,:,idx].double();rhs=a[:,:,idx].double()
        sol=(torch.linalg.pinv(mat,rtol=1e-5,hermitian=True)@rhs.unsqueeze(-1)).squeeze(-1)
        upper=(rhs*sol).sum(-1).clamp_min(0)
        assert (upper <= err+1e-6).all()
        values[name]=(upper.mean(1).float(),None)
        if len(idx)==1:
            c=sol.clamp(-1,1);bounded=(2*rhs*c-mat.squeeze(-1)*c*c).squeeze(-1)
            assert (bounded<=upper+1e-10).all()
            values[name]=(values[name][0],bounded.mean(1).float())
    return err,g,a,values

def source_id(role):
    src=identity(role) if role in ROLES else {'published':file_hash(SCOPE/f'{role}_point.csv.gz')}
    paths=[HERE/'local_credit_model.py',HERE/'prepare_credit.py',SCOPE/'fixed_history/source_freeze.json',SCOPE/'fixed_center/signed_42_1200.pt',SCOPE/'controls/matched_lock.json',V5/'combination/multi/combine_fforma6.json']
    return dict(role=role,src=src,components={p.name:file_hash(p) for p in paths})

def outdir(role):
    h=hashlib.sha256(json.dumps(source_id(role),sort_keys=True).encode()).hexdigest()[:14]
    return CACHE/(role+'_'+h)

@torch.inference_mode()
def run(role):
    where=outdir(role);where.mkdir(parents=True,exist_ok=True)
    if (where/'moments.pt').exists():return
    start=time.perf_counter();model=Library();parts=[];meta=[];orows=[]
    for batch,(obs,rows) in enumerate(stream(role)):
        x,b,v=[obs[k].cuda() for k in ('x','b','v')]
        base,raw=model(x,b,v)
        # Legal projection consumes only the issued fields. Truth is introduced only after the basis is formed.
        for granularity in ('window','five','local'):
            p=perpendicular(tiles(raw,granularity))
            e=tiles((obs['y'].cuda()-base).unsqueeze(1),granularity)
            err,g,a,values=oracle(e,p)
            arr=torch.stack([err.mean(1)]+[v for tup in values.values() for v in tup if v is not None],1).cpu().numpy()
            names=['base']+[k+'_'+s for k,tup in values.items() for s,xval in zip(['upper','bounded'],tup) if xval is not None]
            for row,vals in zip(rows,arr):orows.append(dict(**row,role=role,granularity=granularity,**dict(zip(names,vals))))
            if granularity=='local':
                f=features(x,base,p)
                assert torch.isfinite(f).all()
                parts.append([z.cpu() for z in (f,g,a,err)])
        if role not in ROLES[:2]:
            torch.save(dict(x=x.cpu(),b=base.cpu(),y=obs['y'],p=p.cpu(),rows=rows),where/f'{batch:04}.pt')
        meta.extend(rows)
    bundle=dict(meta=meta,tensors=[torch.cat(z) for z in zip(*parts)],identity=source_id(role))
    tmp=where/'moments.tmp';torch.save(bundle,tmp);tmp.replace(where/'moments.pt')
    pd.DataFrame(orows).to_csv(HERE/f'{role}_oracle.csv.gz',index=False)
    (HERE/f'{role}_cache.json').write_text(json.dumps(dict(identity=bundle['identity'],moments_sha=file_hash(where/'moments.pt'),cache_name=where.name,windows=len(meta),files=len({(r['domain'],r['file']) for r in meta}),seconds=time.perf_counter()-start),indent=2)+'\n')
    print(role,len(meta),time.perf_counter()-start,flush=True)

if __name__=='__main__':
    x=argparse.ArgumentParser();x.add_argument('roles',nargs='+',choices=ROLES+DEV);a=x.parse_args();device();torch.set_num_threads(1)
    for role in a.roles:run(role)
