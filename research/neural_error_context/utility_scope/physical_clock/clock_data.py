"""Build observed-motion derivative axes and exact moment tensors."""
import hashlib
import json
import os

import torch

from direction_data import by_ref,device,prepare,subsets,tiles
from episode_data import prepare_episode
from kinematics_data import digest
from causal_state import state_inputs
from readout_data import FIT,VALID,cache_identity,frozen_state
from score_directions import LIBRARY, dot,norm,projected
from shared_directions import HERE
from strong_center import centered



def motion_rate(x):
    last=x[:,-1].unflatten(-1,(2,64))
    patch=(last-last.mean(-1,True)).square().mean((-2,-1)).sqrt()
    floor=.07*patch.square().mean((1,2),True).sqrt()
    new=x[:,-5:].diff(dim=1).square().mean((1,4)).sqrt()
    base=torch.maximum(patch,floor).clamp_min(2e-6)
    return (new/base).clamp(.006,.65)


def lagged(x,delta):
    pos=torch.arange(x.size(1),device=x.device,dtype=x.dtype)[None,:,None,None]-delta[:,None]
    pos=pos.clamp(0,x.size(1)-1)
    floor=pos.floor()
    fetch=lambda k: torch.gather(x,1,k[...,None].expand_as(x).long())
    return torch.lerp(fetch(floor),fetch((floor+1).clamp_max(x.size(1)-1)),(pos-floor)[...,None])


def hat(query):
    centers=query.new_tensor((0.,.5,1.))
    weights=(1-2*(query[...,None]-centers).abs()).clamp_min(0)
    return weights/weights.sum(-1,keepdim=True).clamp_min(1e-8)


ARMS=("frame","motion_axis","motion_coeff","motion_both")


def build(x,c,h,refs,cross,phys):
    from readout_data import proposal_space
    native,old_axes,info=proposal_space(x,c,h,refs,cross,phys)
    library=[]
    for field in [h-c]+[refs[k]-c for k in LIBRARY]:
        library.append(projected(field,library)[0])
    base=refs["native"]-c
    chi=motion_rate(x)
    delay=(.16/chi).clamp(1,6)
    motion,valid=projected(base-lagged(base,delay),library+[native])
    ok=valid & (norm(old_axes["aligned"])>1e-6)
    motion=motion*ok
    frame=old_axes["aligned"]*ok
    lead=torch.arange(1,21,device=x.device,dtype=x.dtype)[None,:,None,None]
    nominal=hat((lead/20).expand(-1,-1,x.size(2),x.size(3)))[0]
    tau=lead*chi[:,None]
    clock=hat(tau/(tau+1))
    feature=torch.cat((info,chi.log()[...,None],delay.log()[...,None],
       dot(frame,motion)[:,0,...,0,None],norm(base-lagged(base,delay))[:,0,...,0,None].log1p()),-1)
    return native,frame,motion,nominal,clock,feature,chi


def instances(role,state):
    raw=prepare(role)
    sample=subsets(raw,role)
    cache=centered(role)
    support=prepare_episode(role)
    assert [raw["meta"][i] for i in sample]==cache["meta"]==support["meta"]
    n=len(sample)
    for i in range(0,n,16):
        j=slice(i,i+16)
        X=tiles(raw["x"][sample[j]].cuda())
        refs={k:tiles(v) for k,v in by_ref(raw["refs"][sample[j]].cuda()).items() if k!="linear"}
        vals={k:cache[k][j].cuda() for k in ("h","y","unit","mag","odd","u")}
        H=vals["h"]
        c=H+state(*state_inputs(vals,slice(None),"state_carry"))
        # Decode the exact held observations, not a reconstructed velocity field.
        obs=raw["x"][sample[j]].cuda()
        from kinematics_data import observed
        phys,persist,_,_=observed(obs)
        cross=support["cross"][j].cuda().reshape(len(obs),6,4,4,8,4).mean(2).movedim(1,3).reshape(len(obs),4,8,24)
        geom=build(X,c,H,refs,cross,torch.cat((phys,persist),-1))
        yield cache["meta"][j],obs,c,vals["y"],vals["unit"][:,0],geom


def moments(r,q):
    target=torch.stack([(r*x).mean(-1) for x in q],-1)
    gram=torch.stack(((q[0]*q[0]).mean(-1),(q[0]*q[1]).mean(-1),(q[1]*q[1]).mean(-1)),-1)
    return target,gram


def identity(role):
    return dict(code=digest(HERE/"clock_data.py"),ancestors=cache_identity(role),new_native_calls=0)


@torch.inference_mode()
def load(role,state):
    from pathlib import Path
    depot=Path(os.environ.get("DIPRED_PHYSICAL_CLOCK_CACHE","/tmp/dipred-physical-clock-v1"))
    depot.mkdir(exist_ok=True,parents=True)
    receipt=identity(role)
    tag=hashlib.sha256(json.dumps(receipt,sort_keys=True).encode()).hexdigest()[:16]
    dest=depot/f"{role}_{tag}.pt"
    if dest.exists():
        d=torch.load(dest,map_location="cpu")
        assert d["identity"]==receipt
        return d
    rows=[]; accum={}
    for meta,_,c,y,scale,geom in instances(role,state):
        u,f,m,frame,clock,x,chi=geom
        r=y-c
        shapes=dict(frame=moments(r,(u,f)),motion=moments(r,(u,m)))
        out=dict(x=x,clock=clock,scale=scale,chi=chi,risk=r.square().mean((1,2,3,4)))
        for mode,(target,gram) in shapes.items():
            out[mode+"_target"]=target
            out[mode+"_gram"]=gram
        for k,v in out.items():
            assert v.isfinite().all(),(role,k)
            accum.setdefault(k,[]).append(v.cpu())
        rows+=meta
    payload=dict(identity=receipt,meta=rows,frame=frame.cpu(),**{k:torch.cat(v) for k,v in accum.items()})
    temp=dest.with_suffix(".part")
    torch.save(payload,temp)
    temp.replace(dest)
    print(role,len(rows),flush=True)
    return payload


if __name__=="__main__":
    device()
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cuda.matmul.allow_tf32=False
    net=frozen_state()
    for name in FIT+VALID:
        load(name,net)
