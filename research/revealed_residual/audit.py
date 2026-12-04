"""Verify every issued array and timestamp, then decompose paired model changes."""
import hashlib,sys
import numpy as np
import pandas as pd
from PIL import Image
from .data import OUT,CACHE,CFG,rows,load,save_json,read_json
from .study import validate_freeze
from .analyze import PRIMARY


def fields(role,tag,seed,row):
    n=len(row["issues"])
    p=CACHE/"issued"/tag/str(seed)/(row["file"]+".bin")
    assert p.stat().st_size==n*2*2*20*32*64*4
    return np.memmap(p,mode="r",dtype=np.float32,shape=(n,2,2,20,32,64))


def audit(role):
    validate_freeze()
    selected_steps=read_json(OUT/"choice.json")["steps"]
    groups=[{r["fingerprint"] for r in rows(s)} for s in ["fit","selection","assessment"]]
    assert all(groups[i].isdisjoint(g) for i in range(3) for g in groups[i+1:])
    folder=OUT/role
    measured={};hashes=0;largest=0.
    for dest in sorted(p for p in folder.iterdir() if p.is_dir()):
        for p in dest.glob("*.npz"):
            tag,seed=dest.name,int(p.stem)
            events=pd.read_csv(dest/(str(seed)+"-events.csv.gz"))
            m=np.load(p)
            measured[tag,seed]=(events,m)
    for tag in PRIMARY:
        assert {s for a,s in measured if a==tag}==({42} if tag=="Native-refresh" else set(CFG["seeds"]))
    snapshots=[]
    for row in rows(role):
        x,b=[v.numpy() for v in load(row)]
        name=row["file"];n=len(b)
        for (tag,seed),(ev,m) in measured.items():
            series=fields(role,tag,seed,row)
            log=ev[ev.file==name].sort_values("k")
            assert log.k.tolist()==list(range(n)) and log.memory_source.tolist()==list(range(-1,n-1))
            assert list(log.valid)==[0]+[1]*(n-1)
            assert log.updates_at_issue.iloc[0]==0
            np.testing.assert_array_equal(log.updates_after.to_numpy()[:-1],log.updates_at_issue.to_numpy()[1:])
            np.testing.assert_array_equal(log.reveal_time.to_numpy()[:-1],log.issue_time.to_numpy()[1:])
            assert log.state.iloc[0]==ev.groupby("file").state.first().iloc[0]
            if tag.endswith("A0") or tag=="Native-refresh":
                assert log.state.nunique()==1 and (log.updates_after==0).all()
            if tag.endswith("A1") or tag.endswith("Fonly"):
                assert log.state.nunique()>1
                assert (log.updates_after-log.updates_at_issue==selected_steps).all()
            if tag.endswith("A1"):
                frozen=tag[:-1]+"0"
                if (frozen,seed) in measured:
                    counterpart=measured[frozen,seed][0]
                    assert log.issued.iloc[0]==counterpart[counterpart.file==name].issued.iloc[0]
            for k,(rec,event) in enumerate(zip(row["issues"],log.itertuples())):
                assert event.h==rec["h"] and event.b==rec["b"] and event.reveal==rec["y"]
                if k:assert event.h==row["issues"][k-1]["y"]
                d,z=series[k]
                assert np.array_equal(b[k]+d,z)
                assert hashlib.sha256(d).hexdigest()==event.c and hashlib.sha256(z).hexdigest()==event.issued
                hashes+=2
            if tag=="Native-refresh":
                assert np.array_equal(b,series[:,1]) and not series[:,0].any()
            err=x[1:].astype("f8")-series[:,1]
            ms=(err**2).mean((-1,-2))
            np.testing.assert_allclose(ms,m[name][:,:,:,1],rtol=1e-10,atol=1e-14)
            diff=m[name][:,:,:,0]-ms-m[name][:,:,:,2]+m[name][:,:,:,3]
            largest=max(largest,np.abs(diff).max())
        for arm,ref in [("DY-M1A1","Simple-M1A1"),("DY-M1A1","IF-single-M1A1")]+[
            (f+"-M1A"+a,f+"-"+r) for f in ("DY","Simple") for a,r in (("0","M0A0"),("1","M1A0"))]:
            for seed in CFG["seeds"]:
                a=fields(role,arm,seed,row)[:,1]
                c=fields(role,ref,seed,row)[:,1]
                update=a.astype("f8")-c
                e=x[1:].astype("f8")-c
                d=2*(e*update).mean((1,3,4));energy=(update**2).mean((1,3,4))
                before=measured[ref,seed][1][name][:,:,:,1].mean(1)
                after=measured[arm,seed][1][name][:,:,:,1].mean(1)
                np.testing.assert_allclose(d-energy,before-after,atol=1e-14)
                part=pd.DataFrame(dict(file=name,seed=seed,arm=arm,ref=ref,
                        round=np.repeat(np.arange(1,n+1),20),lead=np.tile(np.arange(1,21),n),
                        direction=d.ravel(),energy=energy.ravel(),net=(d-energy).ravel()))
                snapshots.append(part)
    assert largest<2e-9
    delta=pd.concat(snapshots)
    delta.to_csv(folder/"incremental.csv.gz",index=False)
    for f in ["lead-mse.png","lead-gain.png","round-gain.png"]:
        assert Image.open(folder/f).size==(1600,640)
    save_json(folder/"audit.json",dict(forecast_field_hashes=hashes,largest_physical_roundoff=float(largest),
            files=len(rows(role)),paired_per_lead_updates=len(delta),issues_verified=hashes//2))


if __name__=="__main__":
    audit(sys.argv[1])
