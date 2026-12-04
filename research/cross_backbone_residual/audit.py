"""Independent checks against the archived physical fields and original measurements."""
import hashlib
import time
import h5py
import numpy as np
import pandas as pd
import torch
from .evaluate import frame_paths, read_frames
from .data import ARMS,CACHE,OUT,RAW,MAN,configure,digest,field,fingerprint,layout,loadjson,rows,tape_file,write_json
from .train import TRACES,WEIGHTS

def sha(x):
    return hashlib.sha256(x.tobytes()).hexdigest()

def main(follow=False):
    from .published import main as published_replay
    configure()
    lock=loadjson(OUT/"lock.json");source=loadjson(OUT/"sources.json")
    files=[r for role in ("fit","val","dev","test") for r in rows(role)]
    assert len({r["file"] for r in files})==len({r["sha256_first200"] for r in files})==81
    for r in files:
        with h5py.File(RAW/r["file"]) as f:
            assert sha(torch.cat([field(f,j) for j in range(0,200,20)],1).numpy())==r["sha256_first200"]
    assert all(digest(WEIGHTS/k)==v for k,v in {**lock["weights"],**loadjson(OUT/"extension-lock.json")["weights"]}.items())
    assert all(digest(OUT/"backbones"/(k+".pt"))==source["hashes"][k] for k in ARMS[1:])
    assert all(digest(OUT/"linear-weights"/k)==v for k,v in {**loadjson(OUT/"linear-lock.json"),**loadjson(OUT/"spatial-lock.json")}.items())
    source_windows=0
    for role in ("fit","val"):
        for r in rows(role):
            z=torch.load(tape_file(role,r["file"]),map_location="cpu");origin,n=layout(role,r)
            with h5py.File(RAW/r["file"]) as f:
                for j in range(n+1):
                    assert torch.equal(z["w"][j],field(f,origin+j*20))
                    if j<n:assert z["ids"][j]==[fingerprint(z["w"][j])]+[fingerprint(z["b"][k][j]) for k in ARMS]
            source_windows+=n
    summaries=[]
    for back in ARMS:
        for role in ("dev","test"):
            while follow and not all(p.is_file() for p in frame_paths(role,back)):
                time.sleep(5)
            q=read_frames(role,back).set_index(["file","window","model","channel","lead"]).sort_index()
            receipt=pd.read_csv(OUT/f"issues-{role}-{back}.csv.gz").set_index(["file","window"])
            err=gain=0.;total=0
            for row in rows(role):
                f=row["file"];start,n=layout(role,row)
                a=np.load(CACHE/"issued"/role/back/(f+".npy"),mmap_mode="r")
                with h5py.File(RAW/f) as src:
                    h=field(src,start)
                    for j in range(n):
                        record=receipt.loc[(f,j+1)];p=a[j];names=record.methods.split()
                        assert names[0]=="raw" and record.history==fingerprint(h)
                        assert sha(p)==record.issued and sha(p[0])==record.raw
                        if j==0:assert np.array_equal(p,np.broadcast_to(p[0],p.shape))
                        h=field(src,start+(j+1)*20)
                        ix=pd.MultiIndex.from_product([names,["u","v"],range(1,21)],names=["model","channel","lead"])
                        values=q.loc[(f,j+1)].reindex(ix)
                        physical=np.square(h.numpy()-p.astype(np.float64)).mean((-1,-2)).reshape(-1)
                        actual=values.mse.to_numpy()
                        np.testing.assert_allclose(physical,actual,atol=1e-10,rtol=5e-8)
                        err=max(err,abs(physical-actual).max())
                        gain=max(gain,abs(values.raw-values.mse-values.A+values.Q).max())
                        total+=len(actual)
            assert total==len(q) and not q.index.duplicated().any() and gain<1e-9
            summaries.append(dict(role=role,back=back,rows=total,max_mse_difference=err,max_AQ_difference=gain,
                                      failed_rows=int(q.failed.sum())))
            print(role,back,total,flush=True)
    published_replay()
    for p in WEIGHTS.glob("*.pt"):
        q=pd.read_csv(TRACES/(p.stem+"-loss.csv.gz"));assert np.array_equal(q.step,np.arange(1,len(q)+1))
        assert np.isfinite(q[["grad_norm","loss"]]).all().all()
        c=pd.read_csv(TRACES/(p.stem+"-curve.csv"));ck=torch.load(p,map_location="cpu")
        v=c[(c.role==("fit_probe" if ck["tag"].startswith("tiny") else "validation"))&(c.step>0)]
        assert ck["step"]==v.loc[v.mse.idxmin(),"step"]
    write_json(OUT/"audit.json",dict(train_val_windows=source_windows,panels=summaries,files=len(files),
               neural_weights=len({**lock["weights"],**loadjson(OUT/"extension-lock.json")["weights"]}),
               analytic_weights=len(loadjson(OUT/"linear-lock.json"))+len(loadjson(OUT/"spatial-lock.json")),frame_rows=sum(x["rows"] for x in summaries),
               failed_rows=sum(x["failed_rows"] for x in summaries),tests=(OUT/"causality.log").read_text().strip()))
if __name__=="__main__":
    import sys
    main("--follow" in sys.argv)
