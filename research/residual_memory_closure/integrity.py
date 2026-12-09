"""Independently hash physical inputs and frozen dependencies, without reading historical outcomes during selection."""
import argparse
import hashlib
import itertools
import h5py
import pandas as pd
from research.temporal_residual.data import ROOT,RAW,CACHE,OUT as SOURCES,field
from research.temporal_residual.evaluation import cylinder_fields
from research.residual_autoresearch.lock import verify as previous_lock
from .common import OUT,SRC,PRIOR,read,write,sha


def main(phase):
    if phase=="historical":
        from .lock import verify
        verify()
    roles=["fit","validation","calibration"] if phase=="source" else ["test","cylinder"]
    src=read(SRC);rows=[];panels=src["source"]
    assert all(not set(panels[a]["ids"])&set(panels[b]["ids"]) for a,b in itertools.combinations(panels,2))
    for f,h in src["dependencies"].items():assert sha(ROOT/f)==h,f
    old=previous_lock()
    checked=pd.read_csv(PRIOR/"long-input-hashes.csv")
    for role in roles:
        panel=panels[role]
        assert sha(CACHE/f"{role}.pt")==panel["cache"]
        assert sha(SOURCES/f"source-{role}.json")==panel["source"]
        sub=checked[checked.role==role]
        assert list(zip(sub.file,sub.start))==[(r["file"],r["start"]) for r in panel["long"]]
        for filename,g in sub.groupby("file",sort=False):
            if role=="cylinder":
                data=[cylinder_fields(filename)]
            else:
                with h5py.File(RAW/filename,"r") as f:data=[field(f,int(start),200) for start in g.start]
            for x,r in zip(data,g.itertuples()):
                digest=hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()
                assert digest==r.sha256,(role,filename,r.start)
                rows.append((role,filename,int(r.start),digest))
    pd.DataFrame(rows,columns=["role","file","start","sha256"]).to_csv(OUT/f"inputs-{phase}.csv",index=False)
    write(OUT/f"integrity-{phase}.json",dict(roles=roles,segments=len(rows),disjoint=True,
        source=sha(SRC),native=sha(ROOT/"reliability/checkpoints/current.pt"),dependencies=len(src["dependencies"]),
        old_lock=sha(PRIOR/"lock.json"),old_locked_files=len(old["files"])))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("phase",choices=["source","historical"]);main(p.parse_args().phase)
