"""Replay existing evaluation observations and store full-resolution stage fields."""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
import torch

from acquire_poitiers import CACHE,sha_file,write
from data_band import MatchedWindows
from episode_model import coarse
from fit_horizon_state import save_receipt
from hidden_cache import Capture,RECORD,tensor_keys
from ridge_data import FOLDS
from run_innovations import read_json
from train_prefix import configure

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"full_resolution"
SCOPES=("measured_original","original_endpoints")


def selected(bank):
    windows={}
    ledger=[]
    for fold,_ in enumerate(FOLDS):
        _,_,panels,*_=bank.fold(fold)
        for p in panels:
            if p.scope not in SCOPES:
                continue
            v=p.data["x"].cpu()
            specs=p.data["rows"][["file","group","rate","boundary"]].to_dict("records")
            for row,key,a,b in zip(specs,tensor_keys(v),v,p.data["refs"]["native"].cpu()):
                assert key not in windows
                windows[key]=(a.clone(),b.clone())
                ledger.append(dict(**row,fold=fold,scope=p.scope,inputs=key))
    return windows,pd.DataFrame(ledger)


@torch.inference_mode()
def issue(smoke):
    torch.backends.cuda.matmul.allow_tf32=False
    bank=MatchedWindows()
    cases,ledger=selected(bank)
    identity=dict(code=sha_file(__file__),protocol=sha_file(ROOT/"BANDS.md"),native=sha_file(RECORD/"receipt.json"),
                  source=bank.provenance,counts=ledger.groupby("scope").size().to_dict(),
                  windows_sha256=hashlib.sha256("".join(cases).encode()).hexdigest())
    content=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:20]
    path=CACHE/f"full-native-stage-directions-{content}.pt"
    if (OUT/"receipt.json").exists() and not smoke:
        r=read_json(OUT/"receipt.json")
        assert r["identity"]==identity and r["tensor"]==sha_file(path)
        return
    cap=Capture()
    fields,out,scalars=[],[],[]
    def record(_,__,y):
        fields.append(y.unflatten(1,(2,20))*cap.native.std+cap.native.mean)
    hook=cap.network.out.register_forward_hook(record)
    keys=list(cases)[:4] if smoke else list(cases)
    try:
        for offset in range(0,len(keys),8):
            ids=keys[offset:offset+8]
            x,b=(torch.stack(items).cuda().contiguous() for items in zip(*(cases[k] for k in ids)))
            fields.clear()
            issued,reduced,_=cap(x)
            assert len(fields)==4
            packet=torch.stack(fields,dim=1)
            low=coarse(packet.flatten(0,1)).unflatten(0,(len(ids),4))
            torch.testing.assert_close(low,reduced,atol=2e-6,rtol=1e-5)
            error=(issued-b).square().mean((1,2,3,4)).sqrt()
            assert error.max()<2e-4
            out.append(packet.cpu())
            scalars.extend(dict(inputs=k,rms_m_s=v) for k,v in zip(ids,error.tolist()))
            if offset%32==0 or offset+len(ids)==len(keys):
                print("full resolution Native",offset+len(ids),len(keys),float(error.max()),flush=True)
    finally:
        hook.remove()
    if smoke:
        return
    temp=path.with_suffix(".partial")
    torch.save(dict(keys=keys,fields=torch.cat(out)),temp)
    temp.replace(path)
    OUT.mkdir(exist_ok=True)
    ledger.to_csv(OUT/"windows.csv",index=False)
    pd.DataFrame(scalars).to_csv(OUT/"parity.csv",index=False)
    save_receipt(OUT,"receipt.json",identity=identity,cache=path.name,tensor=sha_file(path),
                 future_labels_in_cache=False,new_native_denoises=4*len(keys),new_confirmation_opened=0)


def load():
    note=read_json(OUT/"receipt.json")
    src=CACHE/note["cache"]
    assert sha_file(src)==note["tensor"] and not note["future_labels_in_cache"]
    r=torch.load(src,map_location="cpu",weights_only=True)
    assert r["fields"].shape==(len(r["keys"]),4,2,20,32,64)
    return dict(zip(r["keys"],r["fields"])),sha_file(OUT/"receipt.json")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--smoke",action="store_true")
    flags=cli.parse_args()
    configure()
    issue(flags.smoke)
