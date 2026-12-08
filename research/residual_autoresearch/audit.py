"""Check source dependencies, release order, paired sample identity and scorer identities."""
import argparse
import itertools
import math
import numpy as np
import torch
from research.observable_dynamics.score import measures,FRAMES,WINDOWS
from research.temporal_residual.data import OUT as SOURCE, CACHE as CACHES, panel
from research.temporal_residual.evaluation import load_block,origins,fingerprint
from .deploy import Predictor
from .record import ROOT,OUT,MODELS,SEEDS,sha,read,write,experiment


def check_arrays(roles,source):
    errors=dict(mean_dynamic=0.,frequency=0.,amplitude_phase=0.)
    files=0;chains=0;cases=0;measured=0;histories={}
    for p in sorted((OUT/"legal").glob("*.npz")):
        role,task,kind,seed,steps=p.stem.split("_")
        if role not in roles:continue
        with np.load(p) as z:
            f=z["frame"].astype(float);w=z["window"].astype(float)
            meta=read(SOURCE/f"source-{role}.json")["cases"] if task=="short" else source[role]["long"]
            assert list(zip(z["files"],z["starts"]))==[(a["file"],a["start"]) for a in meta]
            assert list(z["frame_keys"])==FRAMES and list(z["window_keys"])==WINDOWS
            assert np.isfinite(f).all() and np.isfinite(w).all()
            assert str(z["sources"])==sha(OUT/"sources.json")
            assert str(z["weight_sha"])==sha(MODELS/f"{kind}-{seed}-{steps}.pt")
            a=f.mean(3)
            for name,left,right in [("mean_dynamic",a[...,0],a[...,1]+w[...,0]),("frequency",a[...,1],w[...,1]+w[...,2]),("amplitude_phase",f[...,1],f[...,5]+f[...,6])]:
                errors[name]=max(errors[name],float(np.max(abs(left-right))))
                np.testing.assert_allclose(left,right,atol=3e-11,rtol=3e-6)
            count=1 if task=="short" else 9
            assert f.shape==(len(meta),count,2,20,len(FRAMES))
            expected=0 if task=="short" else (17 if kind.startswith("V-") else 9)*math.ceil(len(meta)/8)
            assert int(z["calls"])==expected
            rec=z["receipts"].reshape(-1,count,4)
            for ix,stream in enumerate(rec):
                assert all(int(v[0])==8*ix and int(v[1])==j for j,v in enumerate(stream))
                if task=="lttta":
                    for j in range(count):
                        key=role,ix,j
                        if key not in histories:
                            histories[key]=fingerprint(load_block(meta[ix*8:ix*8+8],j))
                        assert histories[key]==stream[j,2]
                        measured+=1
                if task=="unobserved":
                    assert (stream[1:,2]==stream[:-1,3]).all();chains+=len(stream)-1
            cases+=len(meta);files+=1
    return dict(archives=files,trajectories_with_repetitions=cases,feedback_transitions=chains,measured_history_matches=measured,max_abs_identity_error=errors)


def denied(func):
    try:func()
    except RuntimeError:return True
    raise AssertionError("An out-of-order release was accepted")


@torch.inference_mode()
def source_stream():
    ids=origins("calibration")[:8]
    x=load_block(ids,0);y=load_block(ids,1);truth=y.clone()
    net=Predictor("W-MIX",271,500,"lttta");net.reset(x)
    assert all(not v.requires_grad for v in itertools.chain(net.native.parameters(),net.head.parameters()))
    denied(lambda:net.score_and_reveal(y))
    p=net.issue();saved=p.clone();p.zero_();denied(net.issue)
    f,w=net.score_and_reveal(y);f0,w0=measures(saved,truth)
    assert np.array_equal(f,f0) and np.array_equal(w,w0)
    y.zero_();assert torch.equal(net.h,truth)
    denied(lambda:net.score_and_reveal(truth))
    net.reset(x);assert torch.equal(net.issue(),saved)
    net.score_and_reveal(truth.flip(2));assert torch.equal(net.h,truth.flip(2))
    ck=np.load(OUT/"legal/calibration_lttta_W-MIX_271_500.npz")
    assert ck["receipts"][0,3]==fingerprint(saved)
    return dict(calls=net.native.calls,replayed_hash=fingerprint(saved),frozen_native=sum(v.numel() for v in net.native.parameters()),
                protected_publication=True,duplicate_release_rejected=True,measurement_copy=True)


@torch.inference_mode()
def replay_locked(lock):
    comparisons=[]
    for task,family in lock["selected"].items():
        k,n=family.split(":")
        for seed in SEEDS:
            stream=Predictor(k,seed,int(n),task)
            if task=="short":
                h,b,y,_=panel("calibration");stream.reset(h[:8])
            else:
                ids=origins("calibration")[:8];stream.reset(load_block(ids,0))
            path=OUT/"legal"/f"calibration_{task}_{k}_{seed}_{n}.npz"
            with np.load(path) as archive:
                issued=[];diff=0.
                for j in range(1 if task=="short" else 9):
                    assert fingerprint(stream.h)==archive["receipts"][j,2]
                    p=stream.issue(b[:8] if task=="short" else None)
                    assert fingerprint(p)==archive["receipts"][j,3];issued.append(p)
                    if task=="lttta":stream.score_and_reveal(load_block(ids,j+1))
                for j,p in enumerate(issued):
                    f,w=measures(p,y[:8] if task=="short" else load_block(ids,j+1))
                    diff=max(diff,float(abs(f-archive["frame"][:8,j]).max()),float(abs(w-archive["window"][:8,j]).max()))
                assert diff==0.
            comparisons.append(dict(task=task,seed=seed,calls=stream.native.calls,identical_fields=len(issued),max_metric_difference=diff))
    return comparisons


def run(phase):
    src=read(OUT/"sources.json");s=src["source"]
    for a,b in itertools.combinations(s,2):assert not set(s[a]["ids"]).intersection(s[b]["ids"])
    for r,v in s.items():
        assert sha(CACHES/f"{r}.pt")==v["cache"] and sha(SOURCE/f"source-{r}.json")==v["source"]
    for p,h in src["dependencies"].items():assert sha(ROOT/p)==h,p
    if phase=="source":roles={"validation","calibration"}
    else:
        from .lock import verify
        verify();roles=set(s)
    with experiment("AUD-"+phase,"B0","Verify physical scores and forecast ownership",dict(phase=phase)) as cost:
        checks=check_arrays(roles,s);release=source_stream()
        replay=replay_locked(verify()) if phase=="final" else []
        write(OUT/f"audit-{phase}.json",dict(**checks,release=release,selected_replay=replay,dependencies=len(src["dependencies"]),
            file_counts={r:len(v["ids"]) for r,v in s.items()},disjoint_trajectory_ids=True))
        cost.update(calls=release["calls"]+sum(i["calls"] for i in replay),result=f"audit-{phase}.json")


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("phase",choices=["source","final"]);run(ap.parse_args().phase)
