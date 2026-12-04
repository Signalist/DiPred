import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from research.residual_20to20.data import digest, roles
from research.simpleres_regression.data import ROOT, OUT as PRIOR, CACHE as BASE_CACHE, base_data, confirm, make
from research.simpleres_regression.evaluate import load_fit
from research.simpleres_regression.model import delta
from reliability.backbone import configure

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
CFG = json.loads((HERE/"protocol.json").read_text())


def panel(role):
    BASE_CACHE.mkdir(parents=True,exist_ok=True)
    if role == "fit":
        return make("distributed", roles()["fit"], lambda r: np.linspace(0,r["frames"]-40,29).round().astype(int))
    if role == "confirmation":
        return confirm()
    if role == "full_track":
        src = json.loads((ROOT/"metadata/manifest.json").read_text())["files"]
        return make("full-track", sorted(src["test"]+src["calibration"],key=lambda r:r["file"]),
                    lambda r:range(0,r["frames"]-39,40))
    return base_data(role)


def base_model(seed):
    lock=json.loads((PRIOR/"extended-lock.json").read_text())
    p=PRIOR/f"extended-{lock['design']}-{seed}.pt"
    assert digest(p)==lock["weights"][str(seed)]
    return load_fit(p)


@torch.no_grad()
def forecast(spec,h,b):
    m,k,mu,sd=spec
    return torch.cat([p+delta(m,k,x,p,mu,sd) for x,p in zip(h.split(12),b.split(12))])


def write_json(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")


def replay():
    configure()
    ref=pd.read_csv(PRIOR/"seed-scores.csv").query("method=='extended'")
    result=[]
    splits={}
    for role in ("fit","selection","assessment","confirmation","full_track"):
        h,b,y,meta=panel(role)
        splits[role]=[{k:r[k] for k in ("file","group","re","aoa","start")} for r in meta]
        if role=="fit":
            continue
        for seed in CFG["seeds"]:
            z=forecast(base_model(seed),h,b)
            mse=(z-y).square().mean((1,2,3,4)).cpu().numpy()
            d=pd.DataFrame({"mse":mse,"file":[r["file"] for r in meta]})
            actual=d.groupby("file").mse.mean().astype(float).mean()
            tag="development" if role=="assessment" else role
            expected=ref.query("role==@tag and seed==@seed").mse.item()
            assert abs(expected-actual)<1e-10,(role,seed,expected,actual)
            result.append(dict(role=role,seed=seed,files=d.file.nunique(),windows=len(d),mse=actual,published=expected))
    keys=[set(r["file"] for r in splits[k]) for k in ("fit","selection","assessment","confirmation")]
    assert sum(map(len,keys))==len(set.union(*keys))
    write_json(OUT/"splits.json",splits)
    pd.DataFrame(result).to_csv(OUT/"baseline-replay.csv",index=False)
    print(pd.DataFrame(result).to_string(index=False))


if __name__=="__main__":
    replay()
