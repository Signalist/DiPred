"""Verify the release against actual source files, selected checkpoints and per-lead arrays."""
import hashlib
import json
import platform
import re
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
import torch
from research.residual_20to20.data import digest
from research.simpleres_regression.data import RAW as SOURCE
from .common import CFG,HERE,OUT,write_json
from .long200.data import LONG
from .long200.evaluate import RAW,BASELINES,BLOCK,TRAJECTORY,DETACHED,INPUT_CONTROL,SINGLE,SPECIAL


def audit():
    roles=["fit","selection","assessment","confirmation"]
    expected=[41,5,12,22]
    split=json.loads((OUT/"splits.json").read_text())
    sets=[{r["file"] for r in split[role]} for role in roles]
    assert [len(x) for x in sets]==expected and len(set.union(*sets))==sum(expected)
    assert {r["file"] for r in split["full_track"]}==sets[-1] and len(split["full_track"])==462
    source_meta=[]
    for i,role in enumerate(roles):
        info=json.loads((LONG/f"sources-{role}.json").read_text())
        cases=pd.DataFrame(info["cases"])
        assert set(cases.file)==sets[i] and cases.groupby("file").size().eq(8 if i==0 else 2).all()
        assert info["native"]["checkpoint_sha256"]==digest(HERE.parents[1]/info["native"]["checkpoint"])
        for file_name,r in cases.groupby("file"):
            with h5py.File(SOURCE/file_name) as f:
                t=f["t"][:].reshape(-1)
                assert len(t)==r.frames.iloc[0] and np.all(np.diff(t)>0)
                end=max(200,int(r.start.max())+220)
                measured=np.stack([f[k][:end,::2,::2] for k in ("u","v")]).astype("f")
                assert hashlib.sha256(measured[:,:200].tobytes()).hexdigest()==r.sha256_first200.iloc[0]
                # All actually scored slices have published physical hashes, including their full horizons.
                for row in r.itertuples():
                    data=measured[:,row.start:row.start+220]
                    assert hashlib.sha256(data.tobytes()).hexdigest()==row.sha256
                source_meta.append(dict(file=file_name,role=role,dt=np.median(np.diff(t)),min_dt=np.diff(t).min(),max_dt=np.diff(t).max()))
    pd.DataFrame(source_meta).to_csv(OUT/"time-grid.csv",index=False)
    sh=json.loads((OUT/"lock.json").read_text())
    for k,v in sh["protocols"].items(): assert digest(HERE/k)==v
    for k,v in sh["weights"].items(): assert digest(OUT/k)==v
    for seed in CFG["seeds"]:
        for kind in sh["formal"]:
            trace=pd.read_csv(OUT/f"trace-{kind}-{seed}.csv")
            step=torch.load(OUT/f"{kind}-{seed}.pt",map_location="cpu")["step"]
            assert step==trace.loc[trace.mse.idxmin(),"step"]
    for key in ("lock","trajectory-lock","trajectory-detach-lock","trajectory-input-lock","parallel-lock","single-lock"):
        lock=json.loads((LONG/f"{key}.json").read_text())
        if key=="lock": lock=lock["weights"]
        for k,v in lock.items():
            p=LONG/(f"parallel-{k}.pt" if key=="parallel-lock" else k)
            assert digest(p)==v
    for path in LONG.glob("training-*.csv"):
        t=pd.read_csv(path)
        if "training" in t.columns:
            for method,g in t.groupby("training"):
                seed,kind=g.iloc[0][["seed","kind"]]
                ck=LONG/f"{kind}-{method}-{seed}-selected.pt"
                if not ck.exists(): continue
                assert torch.load(ck,map_location="cpu")["step"]==g.loc[g.validation.idxmin(),"step"]
        else:
            seed,kind=t.iloc[0][["seed","kind"]]
            ck=LONG/f"{kind}-{seed}.pt"
            assert torch.load(ck,map_location="cpu")["step"]==t.loc[t.validation.idxmin(),"step"]
    for seed,g in pd.read_csv(LONG/"parallel-training.csv").groupby("seed"):
        assert torch.load(LONG/f"parallel-{seed}.pt",map_location="cpu")["step"]==g.loc[g.validation.idxmin(),"step"]
    short_scores=pd.read_csv(OUT/"seed-scores.csv").set_index(["role","method","seed"])
    short_n=0
    for role in roles+["full_track"]:
        for seed in CFG["seeds"]:
            with np.load(OUT/f"lead-{role}-{seed}.npz") as bag:
                files=bag["trajectory"]
                base=bag["SimpleRes.mse"]
                assert base.shape==(len(files),2,20)
                for key in bag.files:
                    if not key.endswith(".mse"): continue
                    method=key[:-4]
                    mse=bag[key]
                    if method!="SimpleRes":
                        np.testing.assert_allclose(base-mse,bag[method+".A"]-bag[method+".Q"],atol=4e-9,rtol=.001)
                    avg=np.mean([mse[files==f].mean(dtype="d") for f in np.unique(files)])
                    np.testing.assert_allclose(avg,short_scores.loc[(role,method,seed),"mse"],atol=2e-10)
                    short_n+=mse.size
    long_scores=pd.read_csv(LONG/"seed-scores.csv").query("segment=='all'").set_index(["role","stride","model","seed"])
    long_n=0
    for role in roles[1:]:
        for stride,names in [(20,BASELINES+BLOCK+TRAJECTORY+DETACHED+INPUT_CONTROL),(1,BASELINES[:2]+SINGLE+SPECIAL)]:
            for seed in CFG["seeds"]:
                for name in names:
                    with np.load(RAW/f"{role}-{stride}-{name}-{seed}.npz") as d:
                        mse=d["mse"]
                        assert mse.shape==(2*len(sets[roles.index(role)]),2,200)
                        l,r=d["base"]-mse,d["A"]-d["Q"]
                        finite=np.isfinite(l)&np.isfinite(r)
                        np.testing.assert_allclose(l[finite],r[finite],atol=3e-9,rtol=.001)
                        overall=mse.mean(dtype="d") if np.isfinite(mse).all() else np.inf
                        np.testing.assert_allclose(overall,long_scores.loc[(role,stride,name,seed),"mse"],atol=2e-10)
                        long_n+=mse.size
    checks=json.loads((OUT/"entrypoint-check.json").read_text())
    assert {c["calls"] for c in checks}=={1,10,200} and all(c["history_verified"] for c in checks)
    assert set(pd.read_csv(OUT/"costs.csv").native_calls)=={1,10,200}
    for name in ("README.md","REPORT.md"):
        for link in re.findall(r'\]\(([^) ]+)\)',(HERE/name).read_text()):
            if "://" not in link: assert (HERE/link).exists(),(name,link)
    results=dict(python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,
                 pandas=pd.__version__,h5py=h5py.__version__,short_window_channel_lead_scores=short_n,
                 long_window_channel_lead_scores=long_n,independent_trajectories=expected,
                 measured_dt_range=[float(min(r["min_dt"] for r in source_meta)),float(max(r["max_dt"] for r in source_meta))],
                 validated_feedback_calls=[1,10,200],bootstrap_resamples=5000)
    source_paths=sorted(p for root in (HERE,HERE/"long200") for pattern in ("*.py","*.json") for p in root.glob(pattern))
    results["implementation_sha256"]={str(p.relative_to(HERE)):digest(p) for p in source_paths}
    write_json(OUT/"audit.json",results)
    print(json.dumps(results,indent=2))


if __name__=="__main__": audit()
