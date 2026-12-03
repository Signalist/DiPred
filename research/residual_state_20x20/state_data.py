"""One measured prefix, one native forecast. Targets are attached only by build()."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from flow import CHECKPOINT, PROTOCOL, Native, sha
from error_transfer.local_pulse_credit import Trajectory
from error_transfer.reflected_residual_training import Reference
from error_transfer.single_window_condition_transport import roles
from error_transfer.single_window_residual import origins, load_one, predict_cached
from error_transfer.single_window_stage_linear_release import LinearStageRelease
from error_transfer.single_window_stage_observer import trajectory_features

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
CACHE = Path(os.environ.get("DIPRED_STATE_CACHE", "/tmp/dipred-residual-state-20x20"))
UNIT = .02

def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")

def digest(x):
    return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()

def file_hash(path):
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()

def pack(x):
    n, _, t, h, w = x.shape
    a = F.pixel_unshuffle(x.transpose(1, 2).reshape(n*t, 2, h, w), 4)
    return a.reshape(n, t, 32, h//4, w//4).permute(0, 1, 3, 4, 2).contiguous()

def unpack(x):
    n,t,h,w,c = x.shape
    y = F.pixel_shuffle(x.permute(0,1,4,2,3).reshape(n*t,c,h,w),4)
    return y.reshape(n,t,2,h*4,w*4).transpose(1,2)

@torch.no_grad()
def acquire(native, x, competitor=None):
    stages = []
    def collect(layer, args, prediction):
        if len(stages):
            v = args[0]
            half = v.shape[1] // 2
            contribution = F.conv2d(v[:,:half], layer.weight[:,:half].contiguous(), padding=layer.padding)
            stages.append((prediction.unflatten(1,(2,20)), (2*contribution-prediction).unflatten(1,(2,20))))
        else:
            stages.append(None)
    hook = native.net.net.out.register_forward_hook(collect)
    linear = None
    try:
        if competitor is None:
            with Trajectory(native) as trace:
                b,_ = trace.issue(Reference(None),None,x,0)
            calls = trace.calls
        else:
            b,prior,features,calls = trajectory_features(native,competitor.prior,x)
            linear = b + prior + competitor.apply(features["common"],features["decoder"])
    finally:
        hook.remove()
    assert calls == 4*len(x) and len(stages) == 4
    fields = [(x-native.mean)/native.std, (b-native.mean)/native.std,
              (x-x[:,:,-1:])/UNIT, (b-x[:,:,-1:])/UNIT]
    fields.extend(v for step in stages[1:] for v in step)
    return b, torch.cat([pack(v) for v in fields],-1), linear, calls

def build():
    OUT.mkdir(exist_ok=True)
    CACHE.mkdir(parents=True,exist_ok=True)
    native = Native()
    competitor = LinearStageRelease()
    simple = load_one("simple",42)
    from error_transfer.single_window_ridge_state import TAG, R
    starts = json.loads((R / (TAG+"_verification.json")).read_text())["starts"]
    from error_transfer.single_window_residual import checkpoint
    from error_transfer.single_window_stage_linear import TAG as LINEAR
    from error_transfer.single_window_condition_transport import TAG as PRIOR
    files=[CHECKPOINT,PROTOCOL,checkpoint("simple",42),checkpoint("linear_decoder",0,LINEAR),checkpoint("flow_current",0,PRIOR)]
    manifest = dict(files={p.name:sha(p) for p in files}, sampler=[99,66,33,0], sign=0,
                    normalization=dict(mean=native.mean.flatten().tolist(),std=native.std.flatten().tolist()),
                    code=sha(Path(__file__)), splits={})
    for role,(ds,n) in roles().items():
        rows=origins(ds,n)
        assert [[r['file'],r['start']] for r in rows] == starts[role]
        pieces = []
        for i in range(0,len(rows),4):
            batch=ds.load(rows[i:i+4],20)
            x,y=batch[:,:,:20].contiguous(), batch[:,:,20:].contiguous()
            b,f,lin,calls=acquire(native,x,competitor)
            with torch.no_grad():
                sim=predict_cached(simple,native,x,b)
            pieces.append(dict(f=f.cpu(), x=x.cpu(), b=b.cpu(), y=y.cpu(), linear=lin.cpu(), simple=sim.cpu()))
        data={k:torch.cat([v[k] for v in pieces]) for k in pieces[0]}
        data['rows']=[dict(file=r['file'],origin=r['start'],re=r['re']) for r in rows]
        path=CACHE/(role+'.pt')
        torch.save(data,path)
        manifest['splits'][role]=dict(rows=data['rows'],calls=len(rows)*4,
            cache=file_hash(path), arrays={k:digest(v) for k,v in data.items() if k!='rows'},
            split=hashlib.sha256(json.dumps(data['rows'],sort_keys=True).encode()).hexdigest())
        dump(OUT/'cache.json',manifest)
        print(role,len(rows),path.stat().st_size,flush=True)
    filesets=[{r['file'] for r in v['rows']} for v in manifest['splits'].values()]
    assert sum(map(len,filesets))==len(set.union(*filesets))

if __name__=='__main__':
    build()

