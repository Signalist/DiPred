"""Verify archived issued tensors, fixed-reference scores and directional identities."""
import time
import h5py
import numpy as np
import pandas as pd
from .common import PRIMARY,OUT,WORK,PRIOR,RAW,rows,layout,field,digest,loadjson,write_json
from .evaluate import reference_labels
from research.cross_backbone_residual.evaluate import frame_paths
import hashlib

def panel(back,role):
    q=pd.read_csv(OUT/f"frames-{role}-{back}.csv.gz")
    rec=pd.read_csv(OUT/f"issues-{role}-{back}.csv.gz").set_index(["file","window"])
    names=rec.iloc[0].models.split()
    assert not q.duplicated(["file","window","model","lead","channel"]).any()
    fixed=reference_labels()
    cols=["file","window","model","channel","lead","mse"]
    old=pd.concat(pd.read_csv(path,usecols=cols) for path in frame_paths(role,back))
    old=old[old.model.isin(fixed.values())].copy()
    inverse={v:k for k,v in fixed.items()};old["model"]=old.model.map(inverse)
    merged=q[q.model.isin(fixed)].merge(old,on=cols[:-1],validate="one_to_one",suffixes=("","_old"))
    assert len(merged)==12*30*40*len(fixed)
    historical=float(abs(merged.mse-merged.mse_old).max());assert historical<1e-10
    total=0;worst=0.;ortho=0.;eq=0.
    for row in rows(role):
        f=row["file"];origin,n=layout(role,row)
        z=np.load(WORK/"issued"/role/back/(f+".npy"),mmap_mode="r")
        assert z.shape==(n,len(names),2,20,32,64)
        file_rows=q[q.file==f];groups=file_rows.groupby("window",sort=False)
        with h5py.File(RAW/f) as src:
            h=field(src,origin).numpy()
            assert np.allclose(np.diff(np.asarray(src["t"][origin:origin+(n+1)*20]).reshape(-1)),.02,rtol=0,atol=3e-6)
            for j in range(n):
                a=z[j];r=rec.loc[(f,j+1)]
                assert r.models.split()==names and hashlib.sha256(a).hexdigest()==r.published
                assert hashlib.sha256(h).hexdigest()==r.history and hashlib.sha256(a[0]).hexdigest()==r.raw
                if not j:assert np.array_equal(a,np.broadcast_to(a[0],a.shape))
                h=field(src,origin+20*(j+1)).numpy()
                v=groups.get_group(j+1)
                assert list(v.model[::40])==names and np.array_equal(v.lead,np.tile(np.arange(1,21),len(names)*2))
                measured=np.square(h-a.astype(np.float64)).mean((-1,-2)).reshape(-1)
                worst=max(worst,np.max(abs(measured-v.mse.to_numpy())))
                for ref,arm in [("raw","raw"),("none","base_none"),("full","base_full"),("g0","g0")]:
                    diff=measured.reshape(-1,40)[names.index(arm)]-measured.reshape(-1,40)
                    eq=max(eq,np.max(abs(diff.reshape(-1)-v["A_"+ref]+v["Q_"+ref])))
                mean=lambda x:x.to_numpy().reshape(-1,2,20).mean(-1)
                ortho=max(ortho,np.max(abs(mean(v.mse)-mean(v["mean"])-mean(v.dynamic))),
                    np.max(abs(mean(v.A_none)-mean(v.A_mean)-mean(v.A_dynamic))),
                    np.max(abs(mean(v.Q_none)-mean(v.Q_mean)-mean(v.Q_dynamic))))
                total+=len(measured)
    assert total==len(q) and max(worst,ortho,eq)<1e-10
    print("audited",back,role,total,flush=True)
    return dict(back=back,role=role,rows=total,baseline_rows=len(merged),max_baseline=historical,
                max_mse=worst,max_direction=eq,max_window_decomposition=ortho)

def main(follow=False):
    records=[]
    for b in PRIMARY:
        for role in ("dev","test"):
            while follow and not (OUT/f"replay-{role}-{b}.json").exists():time.sleep(4)
            records.append(panel(b,role))
    for name,sha in loadjson(OUT/"lock.json")["weights"].items():assert digest(OUT/"weights"/name)==sha
    write_json(OUT/"audit.json",records)
if __name__=="__main__":
    import sys
    main("--follow" in sys.argv)
