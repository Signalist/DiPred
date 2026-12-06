"""Observed 4/8/12 lead verification for the local signed response."""
import hashlib
import json
import os

import torch

from direction_data import device, prepare, subsets, tiles
from episode_data import EPISODES, Support, prefix_units
from kinematics_data import digest
from readout_data import FIT, VALID, cache_identity
from support_data import CACHE, HERE, corr, diff, normal

KEYS = 9


@torch.no_grad()
def horizon_tokens(x,support):
    if x.ndim !=5 or x.shape[1:]!=(2,20,32,64):
        raise ValueError("horizon verification needs the twenty observed velocity frames")
    keys=[]; values=[]; shuffled=[]
    for cut in EPISODES:
        prefix=x[:,:,:cut].contiguous()
        m=20-cut
        last=prefix[:,:,-1:]
        step=torch.arange(1,m+1,device=x.device,dtype=x.dtype)[None,None,:,None,None]
        anchor=tiles(support.ff(prefix)[:,:,:m])
        neural=tiles(support.transition(prefix,m))
        linear=tiles(last+step*(last-prefix[:,:,-5:-4])/4)
        size=prefix_units(prefix)
        scale=size[:,None,:,:,None]
        error=((tiles(x[:,:,cut:])-anchor)/scale).clamp(-12,12)
        shift=error.roll((1,2),dims=(2,3))
        obs=tiles(prefix)
        divided=obs/scale
        spread=(divided-divided.mean(1,True)).square().mean((1,4)).sqrt()
        rate=(divided[:,-5:].diff(dim=1)).square().mean((1,4)).sqrt()
        for j,d in enumerate((neural,linear)):
            change=((d-anchor)/scale).clamp(-15,15)
            for n in range(0,m,4):
                at=slice(n,n+4)
                local=change[:,at]
                delayed=diff(change)[:,at]
                first=normal(local)
                second=normal(delayed-corr(delayed,first)[:,None,:,:,None]*first)
                def moment(e):
                    v=e[:,at]
                    return torch.stack((corr(v,first),corr(v,second)),-1).clamp(-6,6)
                key=(size.log().clamp(-15,5)/5,spread.log1p(),rate.log1p(),
                     corr(local,local).sqrt().log1p(),corr(delayed,delayed).sqrt().log1p(),
                     torch.full_like(size,cut/20),torch.full_like(size,float(j)),
                     torch.full_like(size,float(n==0)),torch.full_like(size,(n+2.5)/20))
                keys.append(torch.stack(key,-1))
                values.append(moment(error))
                shuffled.append(moment(shift))
    return {k:torch.stack(v,-2) for k,v in (("key",keys),("aligned",values),("misplaced",shuffled))}


@torch.inference_mode()
def horizon_cache(role):
    if role not in FIT+VALID:
        raise ValueError("role is outside the registered development source")
    identity=dict(code=digest(HERE/"horizon_data.py"),source=cache_identity(role),new_native_calls=0)
    key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:16]
    CACHE.mkdir(parents=True,exist_ok=True)
    file=CACHE/f"horizon_{role}_{key}.pt"
    if file.exists():
        result=torch.load(file,map_location="cpu")
        assert result["identity"]==identity
        return result
    raw=prepare(role)
    sel=subsets(raw,role)
    support=Support()
    buf={}
    for i in range(0,len(sel),12):
        x=raw["x"][sel[i:i+12]].cuda()
        for k,v in horizon_tokens(x,support).items():
            assert v.isfinite().all(),(role,k)
            buf.setdefault(k,[]).append(v.cpu())
    result=dict(identity=identity,meta=[raw["meta"][i] for i in sel],
                **{k:torch.cat(v) for k,v in buf.items()})
    p=file.with_suffix(f".{os.getpid()}.part")
    torch.save(result,p)
    p.replace(file)
    print("horizon",role,len(sel),flush=True)
    return result


if __name__=="__main__":
    device()
    torch.backends.cuda.matmul.allow_tf32=False
    for role in FIT+VALID:
        horizon_cache(role)
