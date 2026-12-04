"""One intervention at issue time. Future fields enter only the scoring function."""
import argparse
import hashlib
import io
import json
import os
import tarfile
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pyarrow as pa
import torch
from torch.nn import functional as F
from research.dy_residual.data import digest,read_json
from research.structured_residual.core import Native
from research.residual_mechanism import long_data,panels
from research.residual_mechanism.train import model,setup,DEVICE
from .features import descriptors,proposal,STATE,MOTION,PROPOSAL

HERE=Path(__file__).resolve().parent
OUT=Path(os.environ.get("PULSE_SIGN_OUT",HERE/"results"))
PRIOR=HERE.parent/"residual_mechanism/results"
CFG=read_json(HERE/"protocol.json")
SEEDS=CFG["seeds"]


def nets():
    result={}
    lock=read_json(PRIOR/"long-freeze.json")["weights"]
    with tarfile.open(PRIOR/"models.tar.gz") as tar:
        for arm in CFG["arms"]:
            for seed in SEEDS:
                name=f"long/{seed}/closed_{arm}-physical.pt"
                buffer=tar.extractfile(name).read()
                assert hashlib.sha256(buffer).hexdigest()==lock[name]
                net=model(arm)
                net.load_state_dict(torch.load(io.BytesIO(buffer),map_location=DEVICE))
                result[arm,seed]=net.eval().requires_grad_(False)
    return result


def foil_extended(record):
    with pa.memory_map(str(panels.FOIL/record["path"])) as src:
        stream=iter(pa.ipc.open_stream(src,options=pa.ipc.IpcReadOptions(included_fields=[0,1,2])))
        for _ in range(record["batch"]+1):
            batch=next(stream)
        ix=record["row"]
        assert batch["sim_id"][ix].as_py()==record["file"]
        channels=[np.frombuffer(batch[ch][ix].as_buffer(),"<f4").reshape(record["dims"]) for ch in ("u","v")]
        stride=record["stride"]
        for s in record["starts"]:
            arr=torch.from_numpy(np.stack([x[s*stride:(s+60)*stride:stride] for x in channels]))
            yield F.interpolate(arr,size=(32,64),mode="area"),s


def batches(role):
    if role=="fit":
        rows=read_json(PRIOR/"long-fit-cache.json")["cases"]
        for name,group in sorted({(r["file"],r["group"]) for r in rows}):
            with h5py.File(panels.RAW/name) as f:
                n=f["u"].shape[0]
                blocks=[];cases=[]
                for s in range(0,n-59,60):
                    x=torch.from_numpy(np.stack([f[ch][s:s+60,::2,::2] for ch in ("u","v")]).astype("f4"))
                    blocks.append(x)
                    cases.append(dict(file=name,group=group,start=s))
            x=torch.stack(blocks)
            yield x[:,:,:20],None,x[:,:,20:],cases
    elif role in ("selection","assessment"):
        (h,b,y),cases=long_data.load(role)
        yield h,b[:,:,:20],y[:,:,:40],cases
    else:
        receipt=read_json(PRIOR/(role+"-cache.json"))
        path=panels.CACHE/(role+".pt")
        assert digest(path)==receipt["sha256"]
        h,b,first=torch.load(path)
        cases=receipt["cases"]
        extended=[]
        if role=="foil":
            for record in read_json(PRIOR/"panels.json")["foil"]:
                for x,s in foil_extended(record):
                    c=cases[len(extended)]
                    assert (c["file"],c["start"])==(record["file"],s)
                    extended.append(x)
        else:
            for c in cases:
                s=c["start"]
                with h5py.File(panels.RAW/c["file"]) as f:
                    extended.append(torch.from_numpy(np.stack([f[ch][s:s+60,::2,::2] for ch in ("u","v")]).astype("f4")))
        x=torch.stack(extended)
        assert torch.equal(x[:,:,:20],h) and torch.equal(x[:,:,20:40],first)
        yield h,b,x[:,:,20:],cases


def label(y,base,issued):
    e=y.double()-base.double()
    d=issued.double()-base.double()
    axes=(1,2,3,4)
    before=e.square().mean(axes)
    after=(e-d).square().mean(axes)
    direction=2*(e*d).mean(axes)
    power=d.square().mean(axes)
    torch.testing.assert_close(before-after,direction-power,rtol=1e-9,atol=1e-15)
    return torch.stack((before,after,direction,power),1)


@torch.inference_mode()
def collect(role):
    if role in CFG["evaluation"]:
        from .judge import check_lock
        check_lock()
    native=Native(device=DEVICE)
    correctors=nets()
    rows=[]
    for H,B,Y,cases in batches(role):
        for i in range(0,len(H),12):
            take=slice(i,i+12)
            h,y=H[take].to(DEVICE),Y[take].to(DEVICE)
            assert y.shape[2]==40 and y.isfinite().all()
            b=native(h) if B is None else B[take].to(DEVICE)
            b2=native(b.contiguous())
            state,matched,shuffled=descriptors(h,native.std)
            history=torch.cat((state,matched,shuffled),1).cpu().numpy()
            keys=STATE+MOTION+["mis_"+v for v in MOTION]
            for (arm,seed),net in correctors.items():
                delta=net(h,b)
                features=proposal(h,b,delta).cpu().numpy()
                issued=b+delta
                first=label(y[:,:,:20],b,issued).cpu().numpy()
                second=label(y[:,:,20:],b2,native(issued)).cpu().numpy()
                for j,c in enumerate(cases[take]):
                    row=dict(role=role,file=c["file"],group=c["group"],start=c["start"],arm=arm,seed=seed)
                    row.update(zip(keys,history[j]))
                    row.update(zip(PROPOSAL,features[j]))
                    for k,values in (("first",first[j]),("next",second[j])):
                        row.update(zip([k+"_"+s for s in ("before","after","direction","energy")],values))
                    rows.append(row)
    df=pd.DataFrame(rows)
    assert np.isfinite(df.select_dtypes("number")).all().all()
    df.to_csv(OUT/(role+".csv.gz"),index=False,float_format="%.16g")
    print(role,df.file.nunique(),"files",len(df)//len(correctors),"windows",len(df),"pulse observations",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("roles",nargs="+",choices=["fit","selection",*CFG["evaluation"]])
    args=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    setup()
    for role in args.roles:
        collect(role)
