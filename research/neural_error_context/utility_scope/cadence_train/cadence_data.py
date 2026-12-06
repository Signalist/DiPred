"""Read the same source trajectory at two real cadences and issue each window once."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
SCOPE=HERE.parent
ROOT=SCOPE.parent
sys.path.insert(0,str(SCOPE/"stage_field"))
from stage_data import DIFF,AMP,device,history_endpoint,q_patch,refill,file_hash
from stage_model import StageField
from differential_data import FrozenContexts,output_cues,bundle,stream
from issued import Library,source_id
from state_data import acquire,unpack,UNIT,CHECKPOINT,digest,Native
from fit_state import WEIGHTS,restored
from external_data import read_window
from reserve import ARCH
from mix import ReverseMix
from issue import Issue
from state_data import LinearStageRelease

CACHE=Path(os.getenv("DIPRED_PAIRED_TRAIN_CACHE","/tmp/dipred-paired-cadence-train-v1"))
PAIR_ROLES=("sim_fit","sim_validation")
OLD_ROLES=("fit","train","source_selection","valid")
ANCHOR=SCOPE/"stage_field/history_42_1800.pt"
OLD_NATIVE=SCOPE/"stage_field/final_42_1800.pt"
REFS=("native","strong_direct","simple_refit","linear","fixed_H","older_H","prior_final",
      "ordinary_ridge","ordinary_logit","fforma6","empirical","persistence","past_mean")

def boundaries(length,count=4):
    first,last=38,((length-41)//2)*2
    if last<first:
        raise ValueError("Trajectory does not cover a paired 20-to-20 window")
    return [first+2*round(t*((last-first)//2)/(count-1)) for t in range(count)]

def registered(role):
    r=json.loads((ROOT/"reservation.json").read_text())["panels"][role]
    if role=="sim_validation":
        r=r+json.loads((ROOT/"sim_validation_supplement.json").read_text())["records"]
    eligible={(x["domain"],x["file"]) for x in json.loads((ROOT/f"{role}_lineage.json").read_text())["files"] if x["unique"]}
    r=[x for x in r if (x["domain"],x["file"]) in eligible]
    assert {(x["domain"],x["file"]) for x in r}==eligible
    assert all(x["rates"]==[1,2] and x["modality"]=="numerical" for x in r)
    return r

def raw_pairs(row):
    """Area average one union of physically indexed samples, with no interpolation in time."""
    path=ARCH/row["geometry"]/"hf_dataset"/row["modality"]/row["shard"]
    count=(row["dims"][0]+row["stride"]-1)//row["stride"]
    ends=boundaries(count)
    index=np.array([b+r*np.arange(-19,21) for b in ends for r in [1,2]],dtype=np.int64)
    assert index.min()>=0 and index.max()<count
    with pa.memory_map(str(path)) as source:
        reader=pa.ipc.open_stream(source,options=pa.ipc.IpcReadOptions(included_fields=[0,1,2,13]))
        for _ in range(row["batch"]+1):
            batch=reader.read_next_batch()
        j=row["row"]
        assert batch["sim_id"][j].as_py()==row["file"]
        times=np.frombuffer(batch["t"][j].as_buffer(),"<f8")[::row["stride"]]
        assert len(times)==count and np.allclose(np.diff(times),row["dt"],atol=2e-5)
        ids,inverse=np.unique(index.ravel(),return_inverse=True)
        f=[np.frombuffer(batch[k][j].as_buffer(),"<f4").reshape(row["dims"])[ids*row["stride"]] for k in ("u","v")]
        small=F.interpolate(torch.from_numpy(np.stack(f,axis=1)),size=(32,64),mode="area")
        uv=small[torch.from_numpy(inverse)].reshape(len(index),40,2,32,64).transpose(1,2).contiguous()
    detail=[]
    for j,(b,r) in enumerate((b,r) for b in ends for r in (1,2)):
        ts=times[index[j]]
        assert ts[19]==times[b] and np.allclose(np.diff(ts),r*row["dt"],atol=2e-5)
        detail.append(dict(domain=row["domain"],file=row["file"],group=row["group"],modality=row["modality"],
                           rate=r,member=0,origin=int(index[j,0]//r),dt=r*row["dt"],
                           boundary=b,raw_boundary=b*row["stride"],time_start=float(ts[0]),
                           time_observed=float(ts[19]),time_first_target=float(ts[20]),
                           time_last_target=float(ts[-1])))
    assert torch.equal(uv[::2,:,19],uv[1::2,:,19])
    assert torch.equal(uv[::2,:,1:20:2],uv[1::2,:,10:20])
    assert torch.equal(uv[::2,:,21:40:2],uv[1::2,:,20:30])
    return uv,detail

def state_endpoint(arm):
    path=SCOPE/"stage_field"/f"{arm}_42_1800.pt"
    model=StageField(arm).cuda().eval().requires_grad_(False)
    saved=torch.load(path,map_location="cpu")
    assert (saved["arm"],saved["seed"],saved["budget"])==(arm,42,1800)
    model.load_state_dict(saved["weight"])
    return model


class Context:
    """Same old point benchmarks and the fixed strong H for all new losses."""
    def __init__(self,history_only=False):
        self.history_only=history_only
        self.history=history_endpoint()
        self.strong_history=state_endpoint("history")
        self.history_features=FrozenContexts(("history",))
        if not history_only:
            self.final=state_endpoint("final")
            self.library=Library()
            self.mix={name:ReverseMix("expanded",name) for name in ("ridge","logit")}
        else:
            self.final=None
            self.library=Library(True)
            self.mix={}

    @torch.inference_mode()
    def __call__(self,x,b,v,z=None,benchmarks=True):
        if z is None:
            z=self.library(x) if self.history_only else self.library(x,b,v)
        support,views=self.history_features.caches(x,z,b)
        hist,q_hist,scale,prior=views["history"]
        ho,mem,hq=hist.float(),support.float(),q_hist.float()
        with torch.autocast(device_type="cuda",dtype=AMP):
            old_H=self.history(ho,mem,hq,prior,scale)
            old_patch=q_patch(x,v,old_H,scale).float()
            old_hq=refill(hq,old_patch,history=True)
            H=self.strong_history(ho,mem,old_hq,old_H,scale,None)
        patch=q_patch(x,v,H,scale).float()
        new_hq=refill(hq,patch,history=True)
        if self.history_only:
            fullq=new_hq
            results={}
        else:
            _,q,_=output_cues(x,z,b,old_H)
            with torch.autocast(device_type="cuda",dtype=AMP):
                F0=self.final(ho,mem,refill(q.float(),old_patch),old_H,scale,None)
            fullq=refill(q.float(),patch)
            results=dict(native=b,strong_direct=v,fixed_H=H,older_H=old_H,prior_final=F0,
                         fforma6=z[:,:,0],empirical=z[:,:,1],persistence=x[:,:,-1:].expand_as(x),
                         past_mean=x.mean(2,True).expand_as(x))
            if benchmarks:
                results.update({f"ordinary_{k}":c.from_fields(x,z) for k,c in self.mix.items()})
        return dict(hist=hist,support=support,history_issue=new_hq.half(),issue=fullq.half(),center=H,scale=scale),results


def lock(role):
    common=[Path(__file__),ANCHOR,OLD_NATIVE,DIFF/"history_42_1800.pt",SCOPE/"stage_field/stage_model.py",
            DIFF/"differential_model.py",DIFF/"differential_data.py",SCOPE/"stage_field/stage_data.py",
            SCOPE/"reverse_review/expanded_ridge.pt",
            SCOPE/"reverse_review/expanded_logit.pt",Path(sys.modules["state_data"].__file__),
            Path(sys.modules["external_data"].__file__),CHECKPOINT,WEIGHTS/"normalization.pt",
            WEIGHTS/"direct_long_42_best.pt",WEIGHTS/"simple_fit_42_best.pt"]
    if role in PAIR_ROLES:
        common.extend([ROOT/"reservation.json",ROOT/"sim_validation_supplement.json",ROOT/f"{role}_lineage.json"])
    return dict(weights_and_code={str(p.name):file_hash(p) for p in common},registered=source_id(role))

@torch.inference_mode()
def prepare(role):
    CACHE.mkdir(exist_ok=True,parents=True)
    ident=lock(role)
    tag=hashlib.sha256(json.dumps(ident,sort_keys=True).encode()).hexdigest()[:16]
    dest=CACHE/f"{role}_{tag}.pt"
    if dest.exists():
        p=torch.load(dest,map_location="cpu")
        assert p["identity"]==ident
        return p
    device()
    context=Context()
    native=Issue("strong")
    simple=restored("simple_fit",42)
    legacy=LinearStageRelease() if role in PAIR_ROLES else None
    numerical=role in PAIR_ROLES
    xs=[];ys=[];out=[];bench=[];rows=[];identity=[];uniq={}
    new_calls=0
    if numerical:
        entry=((raw_pairs(record),record) for record in registered(role))
    else:
        packed=bundle(role)
        entry=((pair,None) for pair in stream(role))
    offset=0
    for data,record in entry:
        if numerical:
            uv,head=data
            # Verify the full native indexing and area adapter against the existing implementation once per role.
            if offset==0:
                for j,r in enumerate([1,2]):
                    ref=record.copy()
                    ref["stride"]*=r
                    ref["dt"]*=r
                    got,t=read_window(ref,[head[j]["origin"]])
                    assert torch.equal(got[0],uv[j]) and t[0]==head[j]["time_start"]
            values=dict(x=uv[:,:,:20].contiguous(),y=uv[:,:,20:].contiguous())
            by_file=f'{record["domain"]}/{record["file"]}'
            hashes={digest(frame) for frame in uv.transpose(1,2).reshape(-1,2,32,64)}
            uniq[by_file]=sorted(hashes)
        else:
            values,head=data
            idx=slice(offset,offset+len(head))
            x,z,y=packed["data"]
            assert packed["rows"][idx]==head
            assert torch.equal(x[idx],values["x"]) and torch.equal(y[idx],values["y"])
        for j in range(0,len(head),8):
            k=slice(j,j+8)
            x,y=[values[name][k].cuda().contiguous() for name in ("x","y")]
            if numerical:
                b,f,linear,calls=acquire(native.native,x,legacy)
                assert calls==4*len(x)
                new_calls+=calls
                v=b+UNIT*unpack(native.direct((f-native.norm["mean"])/native.norm["scale"])[0])
                z=None
            else:
                b,v=[values[n][k].cuda() for n in ("b","v")]
                z=packed["data"][1][offset+j:offset+min(j+8,len(head))].cuda()
                linear=values["linear"][k].cuda() if "linear" in values else torch.full_like(b,float("nan"))
                calls=0
            feat,est=context(x,b,v,z=z)
            est["linear"]=linear
            est["simple_refit"]=b+UNIT*simple.encoder((x-native.native.mean)/native.native.std,(b-native.native.mean)/native.native.std)
            xs.append(x.cpu())
            ys.append(y.cpu())
            out.append({n:p.cpu() for n,p in feat.items()})
            bench.append(torch.stack([est[n] for n in REFS],1).cpu())
            for i,a in enumerate(head[k]):
                row=dict(a,role=role,member=a.get("member",0))
                rows.append(row)
                identity.append(dict(row,x_sha=digest(x[i]),y_sha=digest(y[i]),native_sha=digest(b[i]),
                    observation_endpoint_sha=digest(x[i,:,-1]),new_native_steps=4 if numerical else 0))
        offset+=len(head)
        if numerical and offset%128==0:
            print(role,offset,flush=True)
    assert new_calls==(4*len(rows) if numerical else 0)
    if numerical:
        assert len(rows)%2==0
        for a,b in zip(identity[::2],identity[1::2]):
            assert a["rate"]==1 and b["rate"]==2 and a["file"]==b["file"] and a["time_observed"]==b["time_observed"] and a["observation_endpoint_sha"]==b["observation_endpoint_sha"]
    payload=dict(identity=ident,meta=rows,x=torch.cat(xs),y=torch.cat(ys),refs=torch.cat(bench),frame_index=uniq,
                 **{k:torch.cat([x[k] for x in out]) for k in out[0]})
    temp=dest.with_suffix(".part")
    torch.save(payload,temp)
    temp.replace(dest)
    (HERE/f"{role}_identity.json").write_text(json.dumps(dict(role=role,windows=len(rows),cache=dest.name,sha=file_hash(dest),
                    new_native_steps=new_calls,refs=REFS,identity=ident),indent=2)+"\n")
    pd.DataFrame(identity).to_csv(HERE/f"{role}_physical_receipt.csv.gz",index=False)
    print(role,len(rows),new_calls,flush=True)
    return payload

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("roles",choices=PAIR_ROLES+OLD_ROLES,nargs="+")
    a=p.parse_args()
    for role in a.roles:
        prepare(role)
