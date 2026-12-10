"""Equal-rank spatial tangents vs false and non-native geometry controls."""
import json

import pandas as pd
import torch

from direction_data import by_ref,prepare,subsets,tiles,device
from kinematics_data import digest,physical
from readout_data import batches,frozen_state,CENTERS,VALID
from score_differential import trace
from score_directions import LIBRARY,dot,norm,projected,IDS,PRIOR
from shared_directions import HERE,audit_pair,valid_axes,dot as time_dot

ARMS=("temporal","native_tangent","center_tangent","history_tangent","displaced_tangent")


def slope(x,axis):
    first=x.select(axis,0).unsqueeze(axis)
    last=x.select(axis,x.size(axis)-1).unsqueeze(axis)
    hi=torch.cat((x.narrow(axis,1,x.size(axis)-1),last),axis)
    lo=torch.cat((first,x.narrow(axis,0,x.size(axis)-1)),axis)
    return 0.5*(hi-lo)


def tangent(q):
    physical_field = physical(q)
    return tuple(tiles(slope(physical_field,axis)) for axis in (-1,-2))


def spatial_axes(x,c,refs,h,u,v):
    old=[]
    for arm in [h-c]+[refs[k]-c for k in LIBRARY]:
        old.append(projected(arm,old)[0])
    geographic=tangent(refs["native"]-c)
    by=dict(native_tangent=geographic,center_tangent=tangent(c),
            history_tangent=tangent(h-x[:,-1:]),
            displaced_tangent=tuple(w.roll((1,2),dims=(2,3)) for w in geographic))
    valid=(norm(u)>1e-6)&(norm(v)>1e-6)
    out={"temporal":(u,v)}
    for arm,(a,b) in by.items():
        q,p=projected(a,old)
        w,r=projected(b,old+[q])
        valid=valid & p & r
        out[arm]=(q,w)
    return {k:tuple(axis*valid for axis in pair) for k,pair in out.items()},valid


def field_risks(target,base,scale,proposal):
    e=target-base
    for name,(u,v) in proposal.items():
        vec=0
        for q in (u,v):
            a=dot(e,q).clamp(-scale,scale)
            vec=vec+q*a
        yield name,physical(base+vec)
    yield "frozen",physical(base)


@torch.inference_mode()
def run():
    device()
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cuda.matmul.allow_tf32=False
    state=frozen_state()
    evals=[]
    directions=[]
    shape=[]
    from strong_center import centered
    for role in VALID:
        raw=prepare(role)
        ids=subsets(raw,role)
        central=centered(role)["h"]
        i=0
        for meta,y,scale,data in batches(role,state):
            j=slice(i,i+len(meta))
            rawids=ids[j]
            obs=raw["x"][rawids].cuda()
            x=tiles(obs)
            if role=="sim_validation":
                audit_pair(meta,y,obs)
            h=central[j].cuda()
            refs={name:tiles(a) for name,a in by_ref(raw["refs"][rawids].cuda()).items() if name!="linear"}
            i+=len(meta)
            for center,(c,u,v,_) in data.items():
                proposal,valid=spatial_axes(x,c,refs,h,u,v["aligned"])
                tv=physical(y)
                pc=physical(c)
                z=torch.zeros_like(pc)
                hdr=[dict(m,center=center,seed=42) for m in meta]
                for arm,p in field_risks(y,c,scale,proposal):
                    evals.extend(trace(hdr,arm,p,tv,pc,z,p-pc))
                for info,vv in zip(meta,valid.flatten(1).float().mean(1).tolist()):
                    shape.append(dict(info,center=center,active_rank_fraction=vv))
                if role=="sim_validation":
                    pair_axes={name:valid_axes(*basis) for name,basis in proposal.items()}
                    active=torch.stack([v for _,_,v in pair_axes.values()]).all(0)
                    tiles_n=active.sum((1,2)).clamp_min(1)
                    for arm,(f,s,_) in pair_axes.items():
                        overlap=sum((time_dot(a,b).square()*active).sum((1,2))/tiles_n/2 for a in f for b in s)
                        directions.extend(dict(r,center=center,arm=arm,overlap=o,shared_active=frac)
                           for r,o,frac in zip(meta[::2],overlap.tolist(),active.float().mean((1,2)).tolist()))
        assert i==len(ids)
    p=pd.DataFrame(evals)
    p.to_csv(HERE/"spatial_oracle_leads.csv.gz",index=False)
    pd.DataFrame(shape).to_csv(HERE/"spatial_active_patches.csv",index=False)
    pd.DataFrame(directions).to_csv(HERE/"spatial_oracle_geometry.csv",index=False)
    rec=dict(code=digest(HERE/"spatial_probe.py"),prior=digest(PRIOR),oracle_only=True,native_calls=0,
             rows=len(p),unlocked_velocities=0)
    (HERE/"spatial_oracle.json").write_text(json.dumps(rec,indent=2)+"\n")


if __name__=="__main__":
    run()
