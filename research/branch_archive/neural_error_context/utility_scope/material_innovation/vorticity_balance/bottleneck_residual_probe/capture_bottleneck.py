"""Record deep and skip activations during the existing four-denoise issue path."""
import argparse
import inspect
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch
import torch.nn.functional as F

from acquire import fingerprint,save
from acquire_poitiers import CACHE,sha_file,write
from condition_issue import CHECKPOINT,Native,STEPS,native_defaults,native_map
from issue_centres import CHOICES,observed
from run_innovations import read_json
from train_prefix import configure

ROOT=Path(__file__).resolve().parent
ARCHIVE=ROOT/"capture.json"
GRID=(8,16)
KEYS=("deep","skip","clean")


@torch.no_grad()
def issue(native,x):
    network=native.net.net
    labels=[]
    fields={k:[] for k in KEYS}

    def mark(_,args):
        assert args[1].eq(args[1][0]).all()
        labels.append(int(args[1][0]))

    def record(key):
        def hook(_module,_inputs,value):
            if key=="skip":
                value=F.avg_pool2d(value,2)
            if key=="clean":
                z=value.reshape(len(x),2,20,32,64)
                value=F.avg_pool2d((z*native.std+native.mean).flatten(1,2),4)
            assert value.shape[-2:]==GRID and value.isfinite().all()
            fields[key].append(value)
        return hook

    handles=(network.register_forward_pre_hook(mark),network.mid.register_forward_hook(record("deep")),
             network.enc1.register_forward_hook(record("skip")),network.out.register_forward_hook(record("clean")))
    normal=(x-native.mean)/native.std
    try:
        b=native_map(native,normal,torch.zeros_like(normal))
    finally:
        for h in handles:
            h.remove()
    assert tuple(labels)==STEPS and all(len(a)==4 for a in fields.values())
    return b,{k:torch.stack(v,dim=1) for k,v in fields.items()}


def cache_path(domain,note):
    return CACHE/f"bottleneck-residual-{domain}-{note['sources'][domain]['observation_sha'][:20]}.pt"


def load(domain):
    note=read_json(ARCHIVE)
    path=cache_path(domain,note)
    assert note["target_reads"]==0 and note["receipts"][domain]==sha_file(path)
    # Only the tensors this script issued and hashed are read here.
    return torch.load(path,map_location="cpu",weights_only=False)


@torch.no_grad()
def capture(smoke):
    configure()
    native_defaults()
    native=Native()
    sources={}
    notes={}
    rows=[]
    for domain in CHOICES:
        d,path=observed(domain)
        x=d["x"]
        sources[domain]=dict(observation_sha=sha_file(path),windows=len(x))
        fields={k:[] for k in KEYS}
        block=8
        n=block if smoke else len(x)
        for offset in range(0,n,block):
            sl=slice(offset,offset+block)
            xx=x[sl].cuda().contiguous()
            torch.cuda.synchronize()
            start=perf_counter()
            b,maps=issue(native,xx)
            torch.cuda.synchronize()
            elapsed=(perf_counter()-start)*1000
            error=(b.cpu()-d["shared"]["native"][sl]).flatten(1)
            assert error.abs().max()<1e-4
            torch.testing.assert_close(maps["clean"][:,-1],F.avg_pool2d(b.flatten(1,2),4),rtol=0,atol=1e-7)
            for key,value in maps.items():
                fields[key].append(value.cpu())
            for i,(r,z) in enumerate(zip(d["rows"][sl],error),offset):
                rows.append(dict(domain=domain,index=i,file=r["file"],origin=r["origin"],rate=r["rate"],
                                 denoises=4,rms_m_s=z.square().mean().sqrt().item(),peak_m_s=z.abs().max().item(),
                                 batch_millis=elapsed))
        values={k:torch.cat(v) for k,v in fields.items()}
        assert all(v.shape==(n,4,c,*GRID) for v,c in zip(values.values(),(176,96,40)))
        print(domain,n,{k:tuple(z.shape) for k,z in values.items()},flush=True)
        if not smoke:
            target=cache_path(domain,{"sources":sources})
            save(dict(values,rows=d["rows"],observations=[fingerprint(a) for a in x]),target)
            notes[domain]=sha_file(target)
    stem="capture_smoke" if smoke else "capture"
    table=ROOT/f"{stem}.csv"
    pd.DataFrame(rows).to_csv(table,index=False)
    write(ROOT/f"{stem}.json",dict(code=sha_file(__file__),protocol=sha_file(ROOT/"PROTOCOL.md"),
          backbone=sha_file(CHECKPOINT),native_class=sha_file(inspect.getfile(Native)),
          native_map=sha_file(inspect.getfile(native_map)),architecture=sha_file(inspect.getfile(type(native.net.net))),
          steps=list(STEPS),zero_initial=True,target_reads=0,sources=sources,receipts=notes,
          new_denoises=4*len(rows),table=sha_file(table)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke",action="store_true")
    capture(parser.parse_args().smoke)
