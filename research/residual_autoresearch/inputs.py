"""Hash the exact physical two-channel velocity segments used for long forecasts."""
import hashlib
import h5py
import pandas as pd
from research.temporal_residual.data import RAW,field,read,HERE as OLD
from research.temporal_residual.evaluation import cylinder_fields
from .record import OUT
from .lock import verify


def main():
    verify();src=read(OUT/"sources.json")["source"]
    external={r["file"]:r["window_sha"] for r in read(OLD/"cylinder.json")}
    rows=[]
    for role,panel in src.items():
        for m in panel["long"]:
            if role=="cylinder":x=cylinder_fields(m["file"])
            else:
                with h5py.File(RAW/m["file"],"r") as source:x=field(source,m["start"],200)
            digest=hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()
            if role=="cylinder":assert digest==external[m["file"]]
            rows.append(dict(role=role,file=m["file"],start=m["start"],frames=200,sha256=digest))
    pd.DataFrame(rows).to_csv(OUT/"long-input-hashes.csv",index=False)


if __name__=="__main__":main()
