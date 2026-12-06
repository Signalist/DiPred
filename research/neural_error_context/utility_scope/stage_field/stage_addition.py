"""Share the exact selected final-only physical forecast across the additive arms."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from stage_data import HERE,TRAIN,VALID,CACHE,AMP,prepare,q_patch,device,bundle,file_hash
from stage_model import StageField,batch

OUT=HERE/"additive"
FIXED=HERE/"final_42_900.pt"
ARMS=("stage","final","last","shifted")


def final_endpoint():
    head=StageField("final").cuda().eval().requires_grad_(False)
    ck=torch.load(FIXED,map_location="cpu")
    assert (ck["arm"],ck["seed"],ck["budget"])==("final",42,900)
    head.load_state_dict(ck["weight"])
    return head


@torch.inference_mode()
def overlay(role):
    base,maps=prepare(role)
    OUT.mkdir(exist_ok=True)
    lock={p.name:file_hash(p) for p in (Path(__file__),FIXED,HERE/"stage_model.py",HERE/f"{role}_identity.json")}
    token=hashlib.sha256(json.dumps(lock,sort_keys=True).encode()).hexdigest()[:18]
    path=CACHE/f"final_ref_{role}_{token}.pt"
    if path.exists():
        a=torch.load(path,map_location="cpu")
        assert a["identity"]==lock
        return base,{**maps,"center":a["center"],"patch":torch.cat((maps["patch"][:,:,:4],a["extra"]),2)}
    device()
    x,_,y=bundle(role)["data"]
    assert torch.equal(y,base["y"])
    dataset={**base,**maps}
    head=final_endpoint()
    parts=[]
    for j in range(0,len(x),12):
        ix=slice(j,j+12)
        inputs,_=batch(dataset,ix,"final")
        scale=inputs[-2]
        with torch.autocast(device_type="cuda",dtype=AMP):
            fixed=head(*inputs)
        d=q_patch(x[ix].cuda(),fixed,fixed,scale)[:,:,4:]
        parts.append((fixed.cpu(),d.cpu()))
    field,patch=[torch.cat(v) for v in zip(*parts)]
    tmp=path.with_suffix(".part")
    torch.save(dict(center=field,extra=patch,identity=lock),tmp)
    tmp.replace(path)
    (OUT/f"{role}_center_identity.json").write_text(json.dumps(dict(weights=lock,cache_sha=file_hash(path),
                    cache=path.name,windows=len(field)),indent=2)+"\n")
    return base,{**maps,"center":field,"patch":torch.cat((maps["patch"][:,:,:4],patch),2)}


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--prepare",action="store_true")
    a.add_argument("--seed",type=int,default=42)
    a.add_argument("--steps",type=int,default=900)
    args=a.parse_args()
    if args.prepare:
        for role in VALID+TRAIN:
            _,data=overlay(role)
            print(role,len(data["meta"]),flush=True)
    else:
        from train_stage import train
        train(ARMS,args.seed,args.steps,12,loader=overlay,output=OUT)
