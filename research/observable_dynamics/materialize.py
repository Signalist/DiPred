"""Materialize registered windows only after freezing models. No cache enters Git."""
import os
from pathlib import Path
import numpy as np
import pyarrow as pa
import torch
import torch.nn.functional as F
from research.temporal_residual.evaluation import fingerprint
from .common import HERE,ROOT,CACHE,OUT,read,write


def main():
    from .freeze import verify
    verify()
    reg=read(HERE/"reservation.json")
    ids=set(reg["files"])
    gaps={r["file"]:r["temporal_gap_origin"] for r in read(HERE/"overlap-audit.json")["rows"]}
    folder=Path(os.environ.get("PIV_ARCHIVE",ROOT.parents[1]/"OLD/DATASET-5PDE"))/"cylinder/hf_dataset/numerical"
    rows=[]
    for path in sorted(folder.glob("*.arrow")):
        with pa.memory_map(str(path)) as f:
            info=pa.ipc.open_stream(f,options=pa.ipc.IpcReadOptions(included_fields=[0,3,4,5]))
            positions=[(k,i,r["sim_id"],(r["shape_t"],r["shape_h"],r["shape_w"]))
                       for k,batch in enumerate(info) for i,r in enumerate(batch.to_pylist()) if r["sim_id"] in ids]
        if not positions: continue
        with pa.memory_map(str(path)) as f:
            stream=pa.ipc.open_stream(f,options=pa.ipc.IpcReadOptions(included_fields=[0,1,2,13]))
            for k,batch in enumerate(stream):
                for kk,i,name,shape in positions:
                    if k!=kk: continue
                    assert batch["sim_id"][i].as_py()==name
                    stride=reg["stride"]
                    dt=np.frombuffer(batch["t"][i].as_buffer(),"<f8")[::stride]
                    assert np.allclose(np.diff(dt),reg["dt"],rtol=0,atol=.00002)
                    src=[np.frombuffer(batch[c][i].as_buffer(),"<f4").reshape(shape)[::stride] for c in ("u","v")]
                    origins=list(reg["origins"])
                    if gaps[name] is not None: origins.append(gaps[name])
                    for start in origins:
                        a=torch.from_numpy(np.stack([z[start:start+200] for z in src],1))
                        x=F.interpolate(a,size=(32,64),mode="area").transpose(0,1).contiguous()
                        assert x.shape==(2,200,32,64) and torch.isfinite(x).all()
                        torch.save(x,CACHE/f"reserve-{name}-{start}.pt")
                        rows.append(dict(file=name,start=start,panel="gap" if start==gaps[name] else "reserve",shard=path.name,batch=k,row=i,shape=shape,
                            sha256=fingerprint(x),group=name[:-3],time=float(dt[start]),dt=reg["dt"]))
    assert len(rows)==len(ids)*len(reg["origins"])+sum(s is not None for s in gaps.values())
    for role in ("reserve","gap"):
        write(OUT/f"{role}-source.json",[r for r in rows if r["panel"]==role])


if __name__=="__main__": main()
