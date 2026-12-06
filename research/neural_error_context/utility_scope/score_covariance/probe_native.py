"""Cache legal single-native-trajectory relations and true source-only targets separately."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

HERE=Path(__file__).resolve().parent
REV=HERE.parent/'reverse_observer'
sys.path.insert(0,str(REV))
from issued import Library
from spatial_cycle import center_net
from fit_state import device, load_split, restored, WEIGHTS
from state_data import Native, CHECKPOINT, acquire, digest, file_hash, UNIT, unpack
from dataset_v5 import iterdata

ROLES=('fit','sim_fit','source_selection','sim_validation')
DEST=Path('/tmp/dipred-denoise-covariance-v1')

def patch(x):
    n=x.shape[0]
    return x.reshape(n,2,20,4,8,8,8).permute(0,3,5,2,1,4,6).reshape(n,32,20,128)

def relation(x):
    d=x-x.mean(2,keepdim=True)
    scale=d.square().mean(-1).clamp_min(1e-12).sqrt()
    z=d/scale[...,None]
    return (z@z.transpose(-2,-1)/128).clamp(-1,1),scale

def transport(g,d):
    eye=torch.eye(20,device=g.device,dtype=torch.bool)
    c=g.masked_fill(eye,0.)
    w=c/c.abs().sum(-1,keepdim=True).clamp_min(1e-8)
    return w@d

def statistics(x,b,v,h,packed,y):
    sx,ex=relation(patch(x))
    sb,eb=relation(patch(b))
    sv,ev=relation(patch(v))
    sh,eh=relation(patch(h))
    native=patch(v-h)
    delta=patch(y-h)
    corrtrue,_=relation(patch(y-v))
    stages=[]
    powers=[]
    for j in range(4,10):
        f=unpack(packed[...,32*j:32*(j+1)])
        g,p=relation(patch(f))
        stages.append(g)
        powers.append(p/p.mean(-1,keepdim=True).clamp_min(1e-8))
    true_g=torch.stack(stages,-1)
    perm=torch.tensor([12,3,17,0,9,15,5,19,6,7,4,13,1,10,2,18,8,14,11,16],device=x.device)
    perm_g=true_g.index_select(2,perm).index_select(3,perm)
    lag=(torch.arange(20,device=x.device)[:,None]-torch.arange(20,device=x.device)[None,:]).abs()
    lag=(lag/19.).expand(len(x),32,-1,-1)
    common=torch.stack((sx,sb,sv,sh,lag),-1)
    power_g=torch.stack([.5*(p[...,None]+p[...,None,:]) for p in powers],-1)
    mats=(native,transport(sv,native),transport(true_g.mean(-1),native),transport(perm_g.mean(-1),native))
    # Return physical fields only in the low-dimensional products used by the direct metric.
    u=torch.stack(mats,-2) # [sample,patch,lead,prototype,pixel]
    raw_pair=u@u.transpose(-2,-1)/128
    align=(u*delta.unsqueeze(-2)).mean(-1)
    target=delta.square().mean(-1)
    assert torch.allclose(true_g,true_g.transpose(2,3),rtol=2e-4,atol=2e-5)
    diagonal=torch.eye(20,dtype=torch.bool,device=x.device)
    return {'cor_features':torch.cat((common,power_g,true_g,perm_g),-1)[:,:,~diagonal],
            'cor_target':corrtrue[:,:,~diagonal],'base':target,'align':align,'gram':raw_pair}

def choose(rows):
    f=pd.DataFrame(rows).reset_index().rename(columns={'index':'original'})
    ii=[]
    for _,g in f.groupby(['domain','file','rate']):
        idx=np.linspace(0,len(g)-1,min(2,len(g)),dtype=int)
        ii.extend(g.iloc[idx].original.tolist())
    return sorted(ii)

def stream(role):
    if role in ('fit','source_selection'):
        raw=load_split(role)
        rows=[dict(file=a['file'],origin=a['origin'],group=str(a['re']),domain='source',modality='real',rate=1) for a in raw['rows']]
        indices=choose(rows)
        for i in range(0,len(indices),8):
            ix=indices[i:i+8]
            yield [raw[k][ix].cuda() for k in ('x','b','f','y')],[rows[j] for j in ix]
    else:
        for src,rows in iterdata(role):
            ix=choose(rows)
            yield [src[k][ix].cuda() for k in ('x','b','y')],[rows[j] for j in ix]

@torch.no_grad()
def run(roles):
    device()
    DEST.mkdir(exist_ok=True)
    n=Native()
    d=restored('direct_long',42)
    normal=torch.load(WEIGHTS/'normalization.pt',map_location='cuda')
    lib=Library(history=True)
    hist=center_net('history')
    for role in roles:
        records=[];data=[];num=0
        for payload,rows in stream(role):
            if len(payload)==4:
                x,b,f,y=payload
                origin='native_cache'
                discrepancy=0.
            else:
                x,old,y=payload
                b,f,_,calls=acquire(n,x.contiguous())
                assert calls==4*len(x)
                origin='issued_here'
                discrepancy=float((old-b).abs().max())
                assert torch.allclose(old,b,rtol=2e-3,atol=2e-5),(role,discrepancy)
                num+=calls
            v=b+UNIT*unpack(d((f-normal['mean'])/normal['scale'])[0])
            z=lib(x)
            h=hist(x,z)
            m=statistics(x,b,v,h,f,y)
            data.append({k:g.cpu() for k,g in m.items()})
            for j,r in enumerate(rows):
                records.append(dict(r,role=role,feature_origin=origin,native_cache_max_difference=discrepancy,digest_x=digest(x[j]),digest_y=digest(y[j]),digest_native=digest(b[j]),digest_latent=digest(f[j])))
        ID=dict(checkpoint=file_hash(CHECKPOINT),normalization=file_hash(WEIGHTS/'normalization.pt'),
                direct=file_hash(WEIGHTS/'direct_long_42_best.pt'),history=file_hash(REV/'expanded_hist_affine_42_1200.pt'),
                issue=file_hash(Path(__file__)),role=role,windows=len(records),new_native_denoises=num)
        raw={k:torch.cat([a[k] for a in data]) for k in data[0]}
        path=DEST/f'{role}.pt';tmp=path.with_suffix('.part')
        torch.save(dict(raw=raw,rows=records,identity=ID),tmp);tmp.replace(path)
        identity=dict(**ID,cache_sha=file_hash(path))
        (HERE/f'{role}_identity.json').write_text(json.dumps(identity,indent=2)+'\n')
        pd.DataFrame(records).to_csv(HERE/f'{role}_selection.csv',index=False)
        print(role,len(records),num,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('roles',nargs='+',choices=ROLES)
    a=p.parse_args();run(a.roles)
