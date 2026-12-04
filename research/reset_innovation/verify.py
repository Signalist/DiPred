"""Cross-check the completed tables, coefficient locks and conditional-gate archives."""
import hashlib
import h5py
import numpy as np
import pandas as pd
from .common import OUT,WEIGHTS,PRIMARY,WORK,RAW,field,layout,rows,loadjson,digest,write_json

def main():
    audit=loadjson(OUT/"audit.json");gates=loadjson(OUT/"gate-lock.json")
    totals=0;worst=0.
    for b in PRIMARY:
        assert digest(OUT/f"gate-{b}.pt")==gates[b]["weight"]
        for role in ("dev","test"):
            if not gates[b]["promote"]:continue
            rec=pd.read_csv(OUT/f"gated-issues-{role}-{b}.csv.gz").set_index(["file","window"])
            q=pd.read_csv(OUT/f"gated-frames-{role}-{b}.csv.gz")
            for row in rows(role):
                f=row["file"];origin,n=layout(role,row)
                fields=np.load(WORK/"issued"/role/b/(f+".gate.npy"),mmap_mode="r")
                z=q[q.file==f]
                with h5py.File(RAW/f) as src:
                    for j in range(n):
                        assert hashlib.sha256(fields[j]).hexdigest()==rec.loc[(f,j+1),"published"]
                        y=field(src,origin+(j+1)*20).numpy()
                        actual=np.square(y-fields[j].astype(np.float64)).mean((-2,-1)).reshape(-1)
                        e=abs(actual-z[z.window==j+1].mse.to_numpy()).max()
                        worst=max(worst,e);assert e<1e-10;totals+=40
    m=pd.read_csv(OUT/"matrix.csv")
    c=pd.read_csv(OUT/"files.csv")
    paired=pd.read_csv(OUT/"paired.csv")
    for (b,role),group in m.groupby(["back","role"]):
        anchor=group.set_index("arm").mse
        raw=c[(c.back==b)&(c.role==role)].groupby("arm").mse.mean().reindex(anchor.index)
        np.testing.assert_allclose(raw,anchor,rtol=1e-10,atol=1e-14)
        for ref in ("raw","base_none","base_full","old_joint","g0","earlier_observation"):
            v=paired[(paired.back==b)&(paired.role==role)&(paired.ref==ref)].set_index("arm").reindex(anchor.index)
            np.testing.assert_allclose(v.gain,100*(1-anchor/anchor[ref]),atol=1e-9)
    source=loadjson(OUT/"sources.json");f=source["folds"]
    assert set(f)==set(source["files"]["fit"]) and set(f.values())==set(range(5))
    for b in PRIMARY:
        cross=pd.read_csv(OUT/f"crossfit-{b}.csv")
        assert set(cross.query("role=='nested_holdout'").outer)==set(range(5))
        assert len(pd.read_csv(OUT/f"matched-{b}.csv").query("chosen"))==14
    write_json(OUT/"verification.json",dict(regular_frame_rows=sum(v["rows"] for v in audit),
        gated_frame_rows=totals,gated_mse_max=worst,archived_baseline_rows=sum(v["baseline_rows"] for v in audit),
        audited_weight_files=len(loadjson(OUT/"lock.json")["weights"]),matrix_rows=len(m),
        paired_rows=len(paired),files=len(set(sum(source["files"].values(),[]))),frozen_backbones=3))
if __name__=="__main__":main()
