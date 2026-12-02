"""Read the existing DiPred decoding activations and clean fields at labels 33 and 0."""
import argparse
import json
from pathlib import Path

import torch
from torch.nn.functional import avg_pool2d

from flow import CHECKPOINT, Native, sha
from .data import CACHE, ROOT, Episodes, groups
from .full_residual import draw
from .full_residual_train import atomic_save
from .residual_change_data import segments
from .simple_res_correspondence_score import load
from .simple_res_dynamics import SCALE

TAG = "decoder_residual"
ARMS = ("final", "clean", "latent")
LABELS = (33, 0)


def observe(native, pool, history, arm=None):
    """Return readout inputs from the unmodified, differentiable native sampling graph."""
    saved = []
    def before(_, args):
        saved.append(avg_pool2d(args[0], 2))
    def after(_, args, value):
        saved.append(avg_pool2d(value.flatten(1, 2), 2))

    model = native.net.net
    hook = None
    if arm is None or arm == "latent":
        hook = model.out.register_forward_pre_hook(before)
    elif arm == "clean":
        hook = model.register_forward_hook(after)
    clean_hook = model.register_forward_hook(after) if arm is None else None
    try:
        point = draw(native, history)
    finally:
        if hook is not None:
            hook.remove()
        if clean_hook is not None:
            clean_hook.remove()
    h = (history-native.mean)/native.std
    p = (point-native.mean)/native.std
    q = point + SCALE*pool(h, p)
    bh, bp, bq = (segments(v) for v in (h, p, q-point))
    context = torch.cat((bh, bp-bh, bq/SCALE, bh-bh.mean(2, keepdim=True)), 1).flatten(1,2)
    def fields(z):
        wave = z.unflatten(1,(2,4,5)).mean(3)
        return torch.cat((z, (wave-wave.mean(2,keepdim=True)).flatten(1,2)), 1)
    if arm == "latent":
        assert len(saved)==4 and saved[-1].shape[1:]==(48,16,32)
        features = torch.stack(saved[-2:], 1)
    elif arm == "clean":
        assert len(saved)==4 and saved[-1].shape[1:]==(40,16,32)
        features = torch.stack([fields(f) for f in saved[-2:]], 1)
    elif arm == "final":
        # Both feature sites are active. Supply the final field and its temporal evolution.
        pooled = avg_pool2d(p.flatten(1,2),2)
        z = pooled.unflatten(1,(2,20))
        changes = torch.diff(z,dim=2,prepend=z[:,:,:1]).flatten(1,2)
        features = torch.stack((fields(changes), fields(pooled)), 1)
    else:
        assert len(saved)==8
        f = torch.stack(saved[-4::2], 1)
        c = torch.stack([fields(v) for v in saved[-3::2]], 1)
        z = c[:,1,:40].unflatten(1,(2,20))
        d = fields(torch.diff(z,dim=2,prepend=z[:,:,:1]).flatten(1,2))
        features = dict(latent=f, clean=c, final=torch.stack((d,c[:,1]),1))
    return q.contiguous(), context, features


def paths(role, seed):
    key = f"{TAG}_{role}_{seed}"
    return CACHE/(key+".pt"), ROOT/"results"/(key+"_inputs.json")


@torch.inference_mode()
def collect(native, ds, role, seed):
    pool, checksum = load("long_pool_fixed", seed, native)
    cases = ds.cases(200, role, seed)
    cfg = dict(role=role,seed=seed,source=sha(Path(__file__)),pool=checksum,backbone=sha(CHECKPOINT),
               labels=LABELS,cases=[(r["file"],r["start"],r["re"]) for r in cases],
               denoiser_sample_calls=40*len(cases),storage="float16 features, float32 error")
    cache, manifest = paths(role,seed)
    if cache.exists() and manifest.exists():
        previous=json.loads(manifest.read_text())
        assert json.loads(json.dumps(cfg))==previous["config"] and sha(cache)==previous["sha256"]
        return
    blocks={k:[] for k in ("x",*ARMS,"residual","base")}
    trace=[]
    def calls(_,args):
        if not trace:assert not args[0].count_nonzero()
        trace.append(int(args[1][0]))
    hook=native.net.net.register_forward_pre_hook(calls)
    try:
        for batch in groups(cases,4):
            seq=ds.load(batch,200)
            h=seq[:,:,:20].contiguous()
            data={k:[] for k in blocks}
            for j in range(10):
                trace.clear()
                h,x,features=observe(native,pool,h)
                assert trace==[99,66,33,0]
                y=seq[:,:,20+20*j:40+20*j]
                e=(y-h)/SCALE
                fields=dict(x=x.half(), residual=segments(e),base=e.square().mean((1,2,3,4)))
                fields.update({k:v.half() for k,v in features.items()})
                for k,v in fields.items():data[k].append(v.cpu())
            for k,v in data.items():blocks[k].append(torch.stack(v,1))
    finally:
        hook.remove()
    atomic_save(dict(config=cfg,**{k:torch.cat(v) for k,v in blocks.items()}),cache)
    manifest.write_text(json.dumps(dict(config=cfg,sha256=sha(cache)),indent=2)+"\n")
    print("collected",role,seed,len(cases),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seeds",nargs="+",type=int,default=[42,7])
    a=p.parse_args()
    native=Native()
    for role in ("fit","dev"):
        ds=Episodes("dipred",role)
        for seed in a.seeds:collect(native,ds,role,seed)
