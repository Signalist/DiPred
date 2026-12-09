"""Independent NumPy checks of packaged forecasts, source alignment and release hashes."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import numpy as np
from read_case import Dataset,HERE

@lru_cache(maxsize=2)
def data(root):return Dataset(root)

@lru_cache(maxsize=8)
def archive(root,rel):
    with np.load(Path(root)/rel,allow_pickle=False) as z:
        return {(f,int(s)):a for f,s,a in zip(z["files"],z["starts"],z["frame"][:,:,:,:,0])}

def fingerprint(a):return hashlib.sha256(a.tobytes(order="C")).hexdigest()

def visit(args):
    root,entry=args;ds=data(root);r=ds.json(entry["path"])
    fields=r["fields"];get=lambda k:ds.array(fields[k])
    t=r["task"];j=1 if t=="A" else 9
    y,p,h=get("truth_future"),get("prediction"),get("history_actual")
    shape=(2,20*j,32,64)
    assert y.shape==p.shape==shape and h.shape==(j,2,20,32,64)
    assert np.array_equal(h[0],get("history_initial"))
    checks=Counter();max_arch=max_identity=0.
    for key,rel in fields.items():
        a=ds.array(rel)
        assert a.dtype==np.float32 and np.isfinite(a).all(),(entry["path"],key)
    g=ds.json(r["grid"])
    xy=[ds.array(g[k]) for k in ("x","y")]
    assert all(a.shape==(32,64) for a in xy)
    times,indices=[ds.array(g[k]) for k in ("time","source_frame_indices")]
    assert len(times)==20*(j+1) and np.all(np.diff(times)>0) and np.all(np.diff(indices)>0)
    assert fingerprint(y)==g["true_future_sha256"] and fingerprint(h[0])==g["true_history_sha256"]
    assert np.array_equal(y-p,get("remaining_residual"))
    if "backbone" in fields:
        b=get("backbone");assert np.array_equal(y-b,get("true_residual"))
        if "simpleres_correction" in fields:
            v=b+get("simpleres_correction");s=get("simpleres_output")
            np.testing.assert_allclose(v,s,rtol=2e-6,atol=1e-7)
            max_identity=float(np.max(abs(v-s)))
    if "base_output" in fields:
        base=get("base_output")
        assert np.array_equal(y-base,get("increment_target"))
        reconstructed=base+get("candidate_increment")
        np.testing.assert_allclose(reconstructed,p,rtol=2e-6,atol=1e-7)
        max_identity=max(max_identity,float(np.max(abs(reconstructed-p))))
    if "region_increment" in fields:
        q=get("region_increment").transpose(2,3,0,4,1,5).reshape(shape)
        assert np.array_equal(q,get("candidate_increment"))
    rel=r.get("archived_metrics")
    original=archive(root,rel)[r["file"],r["start"]] if rel else None
    for k,w in enumerate(r["windows"]):
        sl=slice(k*20,(k+1)*20);pp=p[:,sl];yy=y[:,sl]
        assert fingerprint(h[k])==w["history_sha256"] and fingerprint(pp)==w["issued_sha256"] and fingerprint(yy)==w["truth_sha256"]
        error=np.square(pp.astype(np.float64)-yy).mean((2,3))
        assert abs(error.mean()-w["mse"])<=1e-11+1e-10*abs(w["mse"])
        if original is not None:
            max_arch=max(max_arch,float(np.max(abs(error-original[k]))))
            np.testing.assert_allclose(error,original[k],rtol=3e-4,atol=2e-8)
            checks["archive_windows"]+=1
        if "archived_batch_hash_match" in w:
            checks["batch_hash_matches" if w["archived_batch_hash_match"] else "batch_hash_missing" if w["archived_batch_hash_match"] is None else "batch_hash_differences"]+=1
        if t=="C":
            assert w["events"]==["issue","score","reveal","state_update"]
            np.testing.assert_allclose(w["scored_mse"],error.mean(),rtol=2e-11)
            if k<j-1:
                assert np.array_equal(h[k+1],yy)
                assert np.array_equal(get("previous_issued_residual")[k],yy-pp)
            checks["score_reveal"]+=1
        if t=="B" and k<j-1:
            assert np.array_equal(h[k+1],pp)
            checks["feedback_edges"]+=1
    return dict(counts=dict(checks),max_archived_frame_mse_abs=max_arch,max_additive_abs=max_identity,windows=j)

def other(ds,manifest):
    for rel in manifest["mechanisms"]:
        r=ds.json(rel)
        for key,path in r["fields"].items():
            a=ds.array(path);assert np.isfinite(a).all(),(rel,key)
        if "oracle/" in rel:assert r["class_of_data"] in ("privileged_diagnostic","legal_reference")
    for rel in manifest["trajectories"]:
        r=ds.json(rel);count=0;last=-np.inf
        for chunk in r["chunks"]:
            q=ds.array(chunk["velocity"]);t=ds.array(chunk["time"])
            assert chunk["start"]==count and q.shape==(2,len(t),32,64) and q.dtype==np.float32
            assert np.isfinite(q).all() and t[0]>last and (np.diff(t)>0).all()
            count+=len(t);last=t[-1]
        assert count==r["frames"]

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--root",default=HERE);ap.add_argument("--workers",type=int,default=1);ap.add_argument("--output")
    a=ap.parse_args();root=str(Path(a.root).resolve());ds=Dataset(root);m=ds.json("manifest.json")
    args=[(root,e) for e in m["cases"]]
    if a.workers>1:
        with ProcessPoolExecutor(a.workers) as pool:results=list(pool.map(visit,args,chunksize=5))
    else:results=list(map(visit,args))
    other(ds,m)
    c=Counter()
    for r in results:c.update(r["counts"])
    summary=dict(cases=len(results),windows=sum(r["windows"] for r in results),**dict(c),
                 max_archived_frame_mse_abs=max(r["max_archived_frame_mse_abs"] for r in results),
                 max_additive_identity_abs=max(r["max_additive_abs"] for r in results),
                 mechanisms=len(m["mechanisms"]),full_trajectories=len(m["trajectories"]))
    if a.output:Path(a.output).write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary))
if __name__=="__main__":main()
