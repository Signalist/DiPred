"""Independently recompute every physical lead from archived 200-frame fields."""
import h5py
import numpy as np
import pandas as pd
from .data import ARMS,PRIMARY,CACHE,OUT,RAW,digest,field,rows,write_json
from .rollout import ORIGINS

def main():
    records=[]
    for role in ("dev","test"):
        for back in ARMS:
            for stage in (["rollout","rollout-trained"] if back in PRIMARY else ["rollout"]):
                fit=stage=="rollout-trained"
                q=pd.read_csv(OUT/f"{stage}-{role}-{back}.csv.gz")
                receipt=pd.read_csv(OUT/f"{stage}-receipts-{role}-{back}.csv")
                if fit:
                    q["stride"]=20;receipt["stride"]=20
                q=q.set_index(["file","origin","stride","method","channel","lead"]).sort_index()
                receipt=receipt.set_index(["file","origin","stride"]).sort_index()
                assert not q.index.duplicated().any() and not receipt.index.duplicated().any()
                dest=CACHE/stage/role/back
                count=0;worst=0.
                for row in rows(role):
                    file=row["file"]
                    with h5py.File(RAW/file) as src:
                        for start in ORIGINS:
                            y=np.concatenate([field(src,start+j).numpy() for j in range(20,201,20)],axis=1)
                            for stride in ((20,) if fit else (20,1)):
                                name=f"{file}-{start}"+("" if fit else f"-{stride}")+".npy"
                                path=dest/name
                                assert digest(path)==receipt.loc[(file,start,stride),"sha256"]
                                p=np.load(path,mmap_mode="r")
                                if fit:
                                    baseline=CACHE/"rollout"/role/back/f"{file}-{start}-20.npy"
                                    np.testing.assert_array_equal(p[0],np.load(baseline,mmap_mode="r")[0])
                                computed=np.square(p.astype(np.float64)-y).mean((-1,-2)).reshape(-1)
                                index=pd.MultiIndex.from_product([["raw","output_only","feedback"],["u","v"],range(1,201)],
                                    names=["method","channel","lead"])
                                expected=q.loc[(file,start,stride)].reindex(index).mse.to_numpy()
                                np.testing.assert_allclose(expected,computed,atol=1e-15,rtol=1e-12)
                                worst=max(worst,np.max(np.abs(computed-expected)));count+=len(computed)
                assert count==len(q) and len(receipt)==len(rows(role))*len(ORIGINS)*(1 if fit else 2)
                records.append(dict(stage=stage,role=role,back=back,forecasts=len(receipt),frame_rows=count,
                                    failed=int(q.failed.sum()),max_mse_difference=worst))
    write_json(OUT/"rollout-audit.json",records)

if __name__=="__main__":main()
