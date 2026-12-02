"""Measure the real MSE cost of choosing between two signed temporal velocity messages."""
import argparse
import json
from pathlib import Path

import torch

from flow import CHECKPOINT, Native, sha
from .data import CACHE, Episodes, ROOT, groups
from .full_residual import draw
from .full_residual_train import atomic_save
from .residual_change_data import segments
from .simple_res_correspondence_score import load
from .simple_res_dynamics import SCALE

TAG = "direction_trust"


def observe(pool, native, history, previous):
    point = draw(native,history)
    gates = []
    pool.observe = lambda k, displacement, gate, message: gates.append(gate)
    try:
        residual = pool((history-native.mean)/native.std, (point-native.mean)/native.std)
    finally:
        pool.observe = None
    q = (point + SCALE*residual).contiguous()
    d = .4*(point[:,:,:16]-history[:,:,:16]).mean(2,keepdim=True)
    if previous is None:
        previous=d
    conflict = (previous>=0)!=(d>=0)
    g=gates[0]-gates[1]
    message=g*d*conflict
    h,p=segments(history),segments(point)
    def repeat(v):
        return (v/SCALE).expand_as(h)
    features=torch.cat(((h-native.mean)/native.std,(p-h)/SCALE,
                        (h-h.mean(2,keepdim=True))/SCALE,segments(residual),
                        repeat(d),repeat(previous),segments(g)),dim=1)
    return q,d,message,features


def paths(seed,role):
    stem=f"{TAG}_{seed}_{role}"
    return CACHE/(stem+".pt"),ROOT/"results"/(stem+"_inputs.json")


@torch.inference_mode()
def collect(native,ds,role,seed):
    net,digest=load("long_pool_fixed",seed,native)
    cases=ds.cases(200,role,seed)
    stored={k:[] for k in ("features","power","dot","base")}
    for batch in groups(cases,4):
        seq=ds.load(batch,200)
        h=seq[:,:,:20].contiguous();prev=None
        blocks={k:[] for k in stored}
        for t in range(0,200,20):
            q,prev,m,x=observe(net,native,h,prev)
            y=seq[:,:,20+t:40+t]
            e=(y-q)/SCALE;m=m/SCALE
            if t:
                for key,value in (("features",x),("power",segments(m.square())),
                                  ("dot",segments(m*e)),("base",e.square().mean((1,2,3,4)))):
                    blocks[key].append(value)
            h=q
        for k in stored:
            stored[k].append(torch.stack(blocks[k],1).cpu())
    cache,manifest=paths(seed,role)
    config=dict(seed=seed,role=role,pool_sha256=digest,backbone_sha256=sha(CHECKPOINT),
                source=sha(Path(__file__)),cases=[(r["file"],r["start"],r["re"]) for r in cases],
                windows=list(range(20,200,20)),calls=40*len(cases))
    data={k:torch.cat(v) for k,v in stored.items()}
    assert data["features"].shape[:4]==(len(cases),9,14,4)
    atomic_save(dict(config=config,**data),cache)
    manifest.write_text(json.dumps(dict(config,bytes=cache.stat().st_size,sha256=sha(cache)),indent=2)+"\n")
    print("collected",role,seed,len(cases),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seeds",type=int,nargs="+",default=[42,7]);args=p.parse_args()
    native=Native()
    for role in ("fit","dev"):
        ds=Episodes("dipred",role)
        for seed in args.seeds:collect(native,ds,role,seed)
