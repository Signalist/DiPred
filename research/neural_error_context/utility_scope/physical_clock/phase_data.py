"""Linearized displacement axes and exact physical-risk moments."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import torch


from clock_data import hat,moments,motion_rate
from direction_data import by_ref,device,prepare,subsets,tiles
from episode_data import prepare_episode
from kinematics_data import digest,observed
from readout_data import FIT,VALID,cache_identity,frozen_state,proposal_space
from score_directions import LIBRARY,dot,norm,projected
from shared_directions import HERE
from causal_state import state_inputs
from strong_center import centered

# A historical module uses the same filename and mutates sys.path.
# Load the registered spatial experiment by exact path.
_spec=importlib.util.spec_from_file_location("physical_clock_tangent_library",HERE/"spatial_probe.py")
_tangent_module=importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_tangent_module)
tangent=_tangent_module.tangent


ARMS=("center_full","center_displaced","center_history","temporal_match")


def bases(x,c,h,refs,cross,phys):
    u,prior,info=proposal_space(x,c,h,refs,cross,phys)
    library=[]
    for direction in [h-c]+[refs[k]-c for k in LIBRARY]:
        library.append(projected(direction,library)[0])
    center=tangent(c)
    displaced=tuple(v.roll((1,2),dims=(2,3)) for v in center)
    shapes={"temporal":(u,prior["aligned"])}
    available=(norm(u)>1e-6)&(norm(prior["aligned"])>1e-6)
    for name,(a,b) in (("center",center),("displaced",displaced)):
        u,q=projected(a,library)
        v,p=projected(b,library+[u])
        shapes[name]=(u,v)
        available=available & p & q
    return ({k:tuple(v*available for v in pair) for k,pair in shapes.items()},available,info)


def covariates(x,info,shapes,phys,cross,h):
    clock=motion_rate(x).log()[...,None]
    def occurrence(p):
        return norm(p)[:,0,...,0,None]
    cv=shapes["center"]
    target=shapes["temporal"]
    extra=(dot(cv[0],target[0])[:,0,...,0,None],dot(cv[1],target[1])[:,0,...,0,None],
           occurrence(h-x[:,-1:]).log1p())
    full=torch.cat((info,clock,*extra),-1)
    # First 43 channels are measured features and short observed-only signed cross-products.
    assert phys.shape[-1]+cross.shape[-1]==43
    pure=torch.cat((phys,cross,torch.zeros_like(info[...,43:]),clock,
                    torch.zeros_like(extra[0]),torch.zeros_like(extra[1]),extra[2]),-1)
    return full,pure


def arm_spec(name):
    geom={"center_full":"center","center_displaced":"displaced","center_history":"center",
          "temporal_match":"temporal"}[name]
    x="history" if name=="center_history" else "full"
    return geom,x


def project_state(obs,h,c,refs,cross):
    # This entry point has only the legal twenty observations and issued fields.
    phys,persist,_,_=observed(obs)
    features=torch.cat((phys,persist),-1)
    x=tiles(obs)
    shapes,active,original=bases(x,c,h,refs,cross,features)
    f,pure=covariates(x,original,shapes,features,cross,h)
    t=torch.arange(1,21,device=x.device,dtype=x.dtype)[None,:,None,None]/20
    knots=hat(t.expand(-1,-1,x.size(2),x.size(3)))[0]
    return shapes,active,f,pure,knots


def reports(role,model):
    raw=prepare(role)
    ids=subsets(raw,role)
    cache=centered(role)
    support=prepare_episode(role)
    assert [raw["meta"][i] for i in ids]==cache["meta"]==support["meta"]
    for i in range(0,len(ids),16):
        j=slice(i,i+16)
        obs=raw["x"][ids[j]].cuda()
        reference={k:tiles(x) for k,x in by_ref(raw["refs"][ids[j]].cuda()).items() if k!="linear"}
        vals={k:cache[k][j].cuda() for k in ("h","y","unit","mag","odd","u")}
        h=vals["h"]
        center=h+model(*state_inputs(vals,slice(None),"state_carry"))
        cross=support["cross"][j].cuda().reshape(len(obs),6,4,4,8,4).mean(2).movedim(1,3).reshape(len(obs),4,8,24)
        results=project_state(obs,h,center,reference,cross)
        yield cache["meta"][j],center,vals["y"],vals["unit"][:,0],results


def identity(role):
    return dict(source=cache_identity(role),phase_code=digest(HERE/"phase_data.py"),
                geometry=digest(HERE/"spatial_probe.py"),native_calls=0)


@torch.inference_mode()
def load_phase(role,model):
    cache=Path(os.environ.get("DIPRED_PHASE_SPACE_CACHE","/tmp/dipred-phase-tangents-v1"))
    cache.mkdir(parents=True,exist_ok=True)
    receipt=identity(role)
    tag=hashlib.sha256(json.dumps(receipt,sort_keys=True).encode()).hexdigest()[:16]
    dest=cache/f"{role}_{tag}.pt"
    if dest.exists():
        result=torch.load(dest,map_location="cpu")
        assert result["identity"]==receipt
        return result
    raw=[]; entries={}
    for meta,c,y,scale,parts in reports(role,model):
        shapes,active,f,pure,knots=parts
        r=y-c
        cells=dict(full=f,history=pure,scale=scale,risk=r.square().mean((1,2,3,4)))
        for k,basis in shapes.items():
            a,b=moments(r,basis)
            cells[k+"_target"]=a
            cells[k+"_gram"]=b
        for k,v in cells.items():
            assert v.isfinite().all(),(role,k)
            entries.setdefault(k,[]).append(v.cpu())
        raw+=meta
    result=dict(meta=raw,phase=knots.cpu(),identity=receipt,**{k:torch.cat(v) for k,v in entries.items()})
    path=dest.with_suffix(".part")
    torch.save(result,path)
    path.replace(dest)
    print(role,len(raw),flush=True)
    return result


if __name__=="__main__":
    device()
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cuda.matmul.allow_tf32=False
    state=frozen_state()
    for r in FIT+VALID:
        load_phase(r,state)
