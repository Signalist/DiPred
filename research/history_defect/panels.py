"""Register the entire remaining eligible foil cohort using metadata only."""
import json
import subprocess
from pathlib import Path
import numpy as np
import pyarrow as pa
import torch
from research.dy_residual.data import digest,read_json,save_json
from research.residual_mechanism import panels as prior
from .train import HERE,OUT,PRIOR,DEVICE
CACHE=HERE.parents[1]/".cache/history-defect"


def register():
    old=read_json(PRIOR/"panels.json")
    excluded={r["file"] for r in old["foil"]}
    for name in old["exclusion_sources"]:
        obj=json.loads(subprocess.check_output(["git","show",prior.CFG["corr"]+":Corrector-no-gt/"+name]))
        if "cohorts" in obj:
            obj=obj["cohorts"]["foil"]
        else:
            obj=next(obj[k] for k in ("new_foil","records","rows","cases") if k in obj)
        excluded.update(r["file"] for r in obj)
    rows=[]
    for path in sorted(prior.FOIL.glob("*.arrow")):
        with pa.memory_map(str(path)) as mem:
            reader=pa.ipc.open_stream(mem,options=pa.ipc.IpcReadOptions(included_fields=[0,3,4,5,13]))
            for ix,batch in enumerate(reader):
                for i,file in enumerate(batch["sim_id"].to_pylist()):
                    re,angle=map(float,Path(file).stem.split("_"))
                    if file in excluded or min(abs(v-re) for v in old["source_re"])<100:
                        continue
                    dims=[batch[k][i].as_py() for k in ("shape_t","shape_h","shape_w")]
                    dt=np.diff(np.frombuffer(batch["t"][i].as_buffer(),"<f8"))
                    stride=round(.02/np.median(dt))
                    if stride<1 or not np.allclose(stride*dt,.02) or min(dims[1:])<64:
                        continue
                    last=(dims[0]-1)//stride+1-40
                    if last>=120:
                        rows.append(dict(file=file,re=re,angle=angle,path=path.name,batch=ix,row=i,dims=dims,stride=stride,starts=[last//3,2*last//3]))
    assert len(rows)==old["archive_eligible"]-len(old["foil"])==len({r["file"] for r in rows})
    save_json(OUT/"registration.json",dict(previous=digest(PRIOR/"panels.json"),excluded=len(excluded),rows=rows))
    print("Eligible remaining files:",[r["file"] for r in rows])


def acquire():
    from .score import check_lock
    check_lock()
    rows=read_json(OUT/"registration.json")["rows"]
    cases,blocks=[],[]
    for row in rows:
        for a,c in prior.foil_fields(row):
            cases.append(dict(**c,sha256=prior.array_hash(a)))
            blocks.append(a)
    h,y=torch.stack(blocks).split(20,dim=2)
    native=prior.Native(device=DEVICE)
    b=prior.predict_native(native,h.contiguous().to(DEVICE)).cpu()
    CACHE.mkdir(parents=True,exist_ok=True)
    path=CACHE/"fresh.pt"
    torch.save((h.contiguous(),b,y.contiguous()),path)
    save_json(OUT/"fresh-cache.json",dict(cases=cases,sha256=digest(path),backbone=native.provenance()["checkpoint_sha256"],base_sha256=prior.array_hash(b),samples_per_window=1))


if __name__=="__main__":
    import sys
    prior.setup()
    {"register":register,"acquire":acquire}[sys.argv[1]]()
