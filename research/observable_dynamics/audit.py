"""Check protocol, parameter and source witnesses, raw metric identities and replay."""
import json
import math
import tempfile
import numpy as np
import pandas as pd
import torch
from research.temporal_residual.data import CACHE as OLD_CACHE, records, simple
from research.temporal_residual.evaluation import origins,load_block,fingerprint
from research.temporal_residual.episode import training_fields
from .common import OUT,HERE,ROOT,WEIGHTS,CACHE,PREVIOUS,read,write,sha,panel
from .deploy import Predictor
from .freeze import verify
from .score import FRAMES,WINDOWS


def check_fail(f):
    try: f()
    except RuntimeError: return
    raise AssertionError("Expected stream guard to reject this call")


@torch.inference_mode()
def main():
    ck=verify()
    checks={}
    sets=[{r["file"] for r in rows} for rows in records().values()]
    assert len(set.union(*sets))==sum(map(len,sets))
    for role in ("fit","validation","calibration","test"):
        h=read(PREVIOUS/f"source-{role}.json")["cache"]
        assert sha(OLD_CACHE/f"{role}.pt")==h
        checks[role]=h
    for role in ("reserve","gap","cylinder"):
        meta=read(OUT/f"{role}-source.json") if role!="cylinder" else read(HERE.parent/"temporal_residual/cylinder.json")
        for m in meta:
            p=CACHE/f"reserve-{m['file']}-{m['start']}.pt" if role!="cylinder" else OLD_CACHE/f"cylinder-{m['file']}.pt"
            assert fingerprint(torch.load(p,map_location="cpu"))==(m.get("sha256") or m["window_sha"])
    n=0;max_error=0
    for role,tasks in ck["panels"].items():
        for task,names in tasks.items():
            for name in names:
                for seed in ([42] if name=="raw" else ck["seeds"]):
                    with np.load(OUT/f"score_{role}_{task}_{name}_{seed}.npz") as z:
                        f,w=z["frame"],z["window"]
                        rows={"test":144 if task=="short" else 24,"cylinder":7,"reserve":16,"gap":8}[role]
                        nb=1 if task=="short" else 9
                        assert f.shape==(rows,nb,2,20,len(FRAMES)) and w.shape==(rows,nb,2,len(WINDOWS))
                        assert np.isfinite(f).all() and np.isfinite(w).all()
                        for l,r in [(f[...,0].mean(3),w[...,0]+f[...,1].mean(3)),
                                    (f[...,1].mean(3),w[...,1]+w[...,2]),(f[...,1],f[...,5]+f[...,6])]:
                            err=np.max(np.abs(l-r)/(np.abs(l)+1e-10))
                            max_error=max(max_error,float(err))
                            assert err<2e-5,(role,name,err)
                        receipt=z["receipts"]
                        batch=1 if role=="cylinder" and task=="short" and name.startswith("diffusion-") else 8
                        assert len(receipt)==math.ceil(rows/batch)*nb
                        for i in range(0,len(receipt),nb):
                            rr=receipt[i:i+nb]
                            if task=="unobserved": assert np.array_equal(rr[:-1,3],rr[1:,2])
                        expected=len(receipt) if task!="short" or role in ("reserve","gap") or name.startswith("diffusion-") else 0
                        assert int(z["calls"])==expected,(name,task,role)
                        n+=1
    legacy_max=0.
    from .score import BASE
    for role in ("test","cylinder"):
        for task,oldbest in BASE.items():
            for name in ("raw","simple",oldbest):
                for seed in ([42] if name=="raw" else ck["seeds"]):
                    ref=PREVIOUS/(f"short-{role}-{name}-{seed}.csv.gz" if task=="short" else
                        f"long-{role}-{task}-{name}-{seed}.csv.gz")
                    table=pd.read_csv(ref).groupby("file").mse.mean()
                    with np.load(OUT/f"score_{role}_{task}_{name}_{seed}.npz") as z:
                        for file,value in table.items():
                            observed=z["frame"][z["files"]==file,...,0].astype(np.float64).mean()
                            error=abs(observed/value-1)
                            assert error<3e-5,(name,file,error)
                            legacy_max=max(legacy_max,error)
    meta=origins("test")[:8]
    h=load_block(meta,0)
    replay={}
    for name in ("spectral-shared","age-learned"):
        net=Predictor("unobserved",name)
        p=net(h)
        with np.load(OUT/f"score_test_unobserved_{name}_42.npz") as z:
            for j in range(9): assert fingerprint(p[:,:,20*j:20*(j+1)])==z["receipts"][j,3]
        net=Predictor("lttta",name)
        check_fail(net.issue);net.reset(h);check_fail(lambda:net.score_and_reveal(h))
        with np.load(OUT/f"score_test_lttta_{name}_42.npz") as z:
            for j in range(9):
                pred=net.issue()
                assert fingerprint(pred)==z["receipts"][j,3]
                check_fail(net.issue)
                pred.zero_() # public output is detached from the stored scoring copy
                score=net.score_and_reveal(load_block(meta,j+1)).cpu().numpy()
                np.testing.assert_allclose(score,z["frame"][:8,j,:,:,0],rtol=2e-6,atol=1e-12)
        check_fail(net.issue);replay[name]=18
    write(OUT/"audit.json",dict(freeze=sha(OUT/"freeze.json"),file_disjoint=True,source_cache_hashes=checks,
          legacy_max_relative_mse_difference=legacy_max,scored_archives=n,max_decomposition_relative_error=max_error,exact_public_replay_blocks=replay,
          information_order="Free histories match preceding issues; measured streams reject double issue and score their protected copy."))


@torch.inference_mode()
def refit():
    from pathlib import Path
    from . import shared,clock_model
    verify()
    raw=training_fields().unflatten(0,(-1,5))[:,[1,3]].flatten(0,1)
    diffs={}
    with tempfile.TemporaryDirectory() as tmp:
        for mod,fn,names in [(shared,shared.fit,["spectral-shared","spectral-teacher","spectral-plain"]),
                             (clock_model,clock_model.train,["age-learned","age-cosine","age-teacher"])]:
            mod.WEIGHTS=mod.OUT=Path(tmp)
            fn(42,raw)
            for name in names:
                a,b=[torch.load(folder/f"{name}-42.pt",map_location="cpu") for folder in (WEIGHTS,Path(tmp))]
                if isinstance(a,dict):
                    effective=lambda ck:torch.einsum("ar,grio->agio",ck["phi"].cfloat(),ck["w"])
                    a,b=effective(a),effective(b)
                d=float((a-b).abs().max())
                torch.testing.assert_close(a,b,rtol=1e-4,atol=1e-5)
                diffs[name]=d
    write(OUT/"refit.json",dict(seed=42,max_abs_effective_coefficient_difference=diffs))


if __name__=="__main__":
    import sys
    (refit if "refit" in sys.argv else main)()
