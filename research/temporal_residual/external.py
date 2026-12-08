"""Replay previously registered numerical cylinder windows on the locked foil models."""
import os

import numpy as np
import pyarrow as pa
import torch
from torch.nn import functional as F
from .data import CACHE,HERE,OUT,ROOT,Native,read,write
from .evaluation import fingerprint,long,short


def prepare():
    from .lock import verify
    verify()
    archive=ROOT.parents[1]/"OLD/DATASET-5PDE"
    rows=read(HERE/"cylinder.json")
    ids=[];parts=[];bases=[]
    native=Native()
    CACHE.mkdir(parents=True,exist_ok=True)
    for row in rows:
        path=os.path.join(os.environ.get("PIV_ARCHIVE",archive),row["geometry"],"hf_dataset",row["modality"],row["shard"])
        with pa.memory_map(path) as f:
            stream=pa.ipc.open_stream(f,options=pa.ipc.IpcReadOptions(included_fields=[0,1,2,13]))
            for _ in range(row["batch"]+1): batch=stream.read_next_batch()
            i=row["row"]
            assert batch["sim_id"][i].as_py()==row["file"]
            dt=np.frombuffer(batch["t"][i].as_buffer(),"<f8")[::row["stride"]]
            assert np.allclose(np.diff(dt),.02,atol=2e-5,rtol=0)
            src=[np.frombuffer(batch[c][i].as_buffer(),"<f4").reshape(row["dims"])[::row["stride"]] for c in ("u","v")]
            chunks=[]
            for start in range(row["start"],row["start"]+200,40):
                a=torch.from_numpy(np.stack([v[start:start+40] for v in src],1))
                chunks.append(F.interpolate(a,size=(32,64),mode="area").transpose(0,1))
            frames=torch.cat(chunks,1).contiguous()
        assert fingerprint(frames)==row["window_sha"],row["file"]
        torch.save(frames,CACHE/f"cylinder-{row['file']}.pt")
        parts.append(frames[:,:40])
        bases.append(native(frames[None,:,:20].cuda().contiguous()).cpu())
        ids.append(dict(file=row["file"],start=row["start"],group=row["group"],sha256=row["window_sha"]))
    torch.save((torch.stack(parts),torch.cat(bases)),CACHE/"cylinder.pt")
    write(OUT/"source-cylinder.json",dict(cases=ids,description="Physical source hashes refer to all 200 frames; short uses first 40."))


@torch.no_grad()
def run():
    from .lock import verify
    lock=verify()
    prepare()
    short("cylinder",lock["external"]["short"])
    for proto in ("unobserved","lttta"):
        long("cylinder",lock["external"][proto],protocols=(proto,))


if __name__=="__main__": run()
