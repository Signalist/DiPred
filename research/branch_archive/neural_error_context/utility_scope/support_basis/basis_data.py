"""Build equal-dimensional, target-free local support directions."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import torch
HERE=Path(__file__).resolve().parent
MATCH=HERE.parent/'support_match'
sys.path.insert(0,str(MATCH))
from evidence import TRAIN,VALID,Support,center_net,device,pack
from support_span import expand,normalized,span_projection,tiling
from state_data import file_hash

ROLES=TRAIN+VALID
ARMS=('signed','magnitude','shifted','motion')
DEST=Path(os.getenv('DIPRED_LOCAL_SUPPORT_BASIS','/tmp/dipred-support-basis-v1'))

def untile(x):
    return x.reshape(len(x),4,8,4,2,5,8,8).permute(0,4,3,5,1,6,2,7).reshape(len(x),2,20,32,64)

def scale(t):
    return t.square().mean(-1).clamp_min(1e-12).sqrt()

def cosine(a,b):
    return ((a*b).mean(-1)/(scale(a)*scale(b)).clamp_min(1e-12)).clamp(-1,1)

@torch.no_grad()
def building(o,z,h,aux,center):
    u=center(o,z)
    directions=[]
    for c in (8,12,16):
        _, alternatives=aux.forecasts(o[:,:,:c].contiguous())
        directions.append(o[:,:,None,c:c+4]-alternatives)
    sample=torch.stack(directions,3).mean(3)
    move=o[:,:,-4:]-o[:,:,-8:-4]
    signed=torch.stack([expand(s) for s in sample.unbind(2)],2)
    modes={'signed':signed, 'magnitude':torch.stack([expand(s.abs()) for s in sample.unbind(2)],2),
           'shifted':signed.roll((8,16),(-2,-1)),
           'motion':torch.stack((expand(move),expand(move.roll(1,2)-move)),2)}
    base=torch.stack([tiling(a).double() for a in (z[:,:,4]-z[:,:,3],z[:,:,5]-z[:,:,2],z[:,:,6]-z[:,:,1],
                                                    z[:,:,0]-h,z[:,:,2]-h)],-1)
    obs=tiling(o-o.mean(2,True))
    off=tiling(u-h)
    shift=tiling(expand(move))
    earlier=tiling(expand(o[:,:,-8:-4]-o[:,:,-12:-8]))
    current=tiling(expand(o[:,:,-4:]-o.mean(2,True)))
    unit=scale(obs)
    freq=torch.arange(4,device=o.device)[None,None,:].expand_as(unit)/3
    cues=[freq,unit.log(),scale(off).log(),scale(shift).log(),scale(earlier).log(),
          cosine(off,shift),cosine(shift,earlier),cosine(off,current),cosine(shift,current)]
    dirs={};all_features={}
    for name,value in modes.items():
        pair=torch.stack([tiling(p).double() for p in value.unbind(2)],-1)
        extra=span_projection(base,pair)
        unit_pair=normalized(extra,unit.double()[...,None,None]).float()
        dirs[name]=unit_pair
        feat=list(cues)
        for j in range(2):
            w=unit_pair[...,j]
            feat.extend((scale(extra[...,j].float()).log(),cosine(w,off),cosine(w,shift),
                         cosine(w,earlier),cosine(w,current)))
        feat.append(cosine(unit_pair[...,0],unit_pair[...,1]))
        all_features[name]=torch.stack(feat,-1)
    return u,dirs,all_features

def mechanics(role):
    data,meta=pack(role)
    anchor=center_net('signed')
    aux=Support()
    o,z,y,k,s,m,h=data
    for i in range(0,len(o),8):
        j=slice(i,i+8)
        x,fields,hold,history=[q[j].cuda() for q in (o,z,y,h)]
        yield building(x,fields,history,aux,anchor),hold,fields[:,:,0],meta[j]

def inputs(role):
    DEST.mkdir(exist_ok=True,parents=True)
    k={'support':file_hash(MATCH/f'{role}_support.json'),'code':file_hash(Path(__file__)),
       'projection':file_hash(MATCH/'support_span.py'),
       'anchor':file_hash(MATCH.parent/'reverse_observer/expanded_affine_42_1200.pt')}
    suffix=hashlib.sha256(json.dumps(k,sort_keys=True).encode()).hexdigest()[:18]
    p=DEST/f'{role}_{suffix}.pt'
    if p.exists():
        a=torch.load(p,map_location='cpu')
        assert a['key']==k
        return a
    meta=[];raw={mode:[] for mode in ARMS};base=[];ff=[]
    for ((u,dirs,cues),y,ffo,rows) in mechanics(role):
        e=tiling(y-u)
        for name in ARMS:
            d=dirs[name]
            gram=d.transpose(-1,-2)@d/640
            dot=(d*e[...,None]).mean(-2)
            raw[name].append([q.cpu() for q in (cues[name],gram,dot)])
        base.append(e.square().mean(-1).cpu())
        ff.append((ffo-y).square().flatten(1).mean(1).cpu())
        meta+=rows
    vals={k:[torch.cat(p) for p in zip(*v)] for k,v in raw.items()}
    ens=dict(key=k,meta=meta,basis=vals,base=torch.cat(base),ff=torch.cat(ff))
    tmp=p.with_suffix('.'+str(os.getpid())+'.part')
    torch.save(ens,tmp)
    tmp.replace(p)
    record=dict(key=k,cache=file_hash(p),windows=len(meta))
    (HERE/f'{role}_identity.json').write_text(json.dumps(record,indent=2)+'\n')
    print(role,len(meta),flush=True)
    return ens

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('roles',nargs='+',choices=ROLES)
    a=p.parse_args()
    device()
    for r in a.roles:
        inputs(r)
