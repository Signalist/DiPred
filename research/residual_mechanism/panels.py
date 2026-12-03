"""Register physical trajectories from metadata, then build one frozen cache per panel."""
import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path
import h5py
import numpy as np
import pyarrow as pa
import torch
from torch.nn import functional as F
from research.structured_residual.core import Native
from research.residual_20to20.data import predict_native
from research.dy_residual.data import digest, read_json, save_json
from .train import CFG, DEVICE, HERE, OUT, setup

RAW=Path(os.environ.get("DIPRED_DATA_ROOT","../../OLD/REALPDE/realpdebench-competition/data/train_real"))
FOIL=Path(os.environ.get("FOIL_ROOT","../../OLD/DATASET-5PDE/foil/hf_dataset/real"))
CACHE=Path(os.environ.get("MECHANISM_CACHE",".cache/residual-mechanism"))


def register():
    previous={
        "long_piv/results/freeze.json":("cohorts","foil"),
        "conditional_rollout/results/roles.json":("new_foil",),
        "error_transfer/results/foil_archive_records.json":("records",),
        "error_transfer/results/prospective_foil_release_cohort.json":("rows",),
        "error_transfer/results/simple_res_external_long_freeze.json":("cases",)}
    excluded=set()
    for name,keys in previous.items():
        raw=subprocess.check_output(["git","show",CFG["corr"]+":Corrector-no-gt/"+name])
        obj=json.loads(raw)
        for k in keys:
            obj=obj[k]
        excluded.update(r["file"] for r in obj)
    registry=read_json(HERE.parents[1]/"metadata/manifest.json")
    source_re={r["re"] for split in registry["files"].values() for r in split}
    groups={}
    for path in sorted(FOIL.glob("*.arrow")):
        with pa.memory_map(str(path)) as mem:
            reader=pa.ipc.open_stream(mem,options=pa.ipc.IpcReadOptions(included_fields=[0,3,4,5,13]))
            for batch_index,batch in enumerate(reader):
                for i,file in enumerate(batch["sim_id"].to_pylist()):
                    re,angle=map(float,Path(file).stem.split("_"))
                    if file in excluded or min(abs(re-v) for v in source_re)<100:
                        continue
                    dims=[batch[k][i].as_py() for k in ("shape_t","shape_h","shape_w")]
                    dt=np.diff(np.frombuffer(batch["t"][i].as_buffer(),"<f8"))
                    stride=round(.02/np.median(dt))
                    if not (stride>=1 and np.allclose(stride*dt,.02) and min(dims[1:])>=64):
                        continue
                    last=(dims[0]-1)//stride+1-40
                    if last<120:
                        continue
                    groups.setdefault(re,[]).append(dict(file=file,re=re,angle=angle,dims=dims,stride=stride,
                        starts=[last//3,2*last//3],path=path.name,batch=batch_index,row=i))
    selected=[min(rows,key=lambda r:hashlib.sha256(("dy-phase-panel-v1"+r["file"]).encode()).digest())
              for _,rows in sorted(groups.items())]
    assert selected,"No distinct qualified archive trajectories"
    registration=dict(exclusion_sources=list(previous),excluded=len(excluded),source_re=sorted(source_re),
                      foil=selected,archive_eligible=sum(map(len,groups.values())),
                      cross22=read_json(HERE.parent/"dy_feedback/results/cross_Re-cases.json"))
    save_json(OUT/"panels.json",registration)
    print("metadata registered",len(selected),"new foil trajectories",len(registration["cross22"])//2,"historical trajectories")


def array_hash(x):
    return hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()


def foil_fields(row):
    with pa.memory_map(str(FOIL/row["path"])) as mem:
        it=iter(pa.ipc.open_stream(mem,options=pa.ipc.IpcReadOptions(included_fields=[0,1,2])))
        for _ in range(row["batch"]+1):
            batch=next(it)
        idx=row["row"]
        assert batch["sim_id"][idx].as_py()==row["file"]
        for start in row["starts"]:
            channels=[]
            for ch in ("u","v"):
                scl=batch[ch][idx]
                x=np.frombuffer(scl.as_buffer(),"<f4").reshape(row["dims"])
                step=row["stride"]
                channels.append(x[start*step:(start+40)*step:step])
            block=F.interpolate(torch.from_numpy(np.stack(channels)),size=(32,64),mode="area")
            yield block,dict(file=row["file"],group=str(row["re"]),start=start)


def acquire():
    lock=read_json(OUT/"freeze.json")
    assert lock["panels"]==digest(OUT/"panels.json")
    reg=read_json(OUT/"panels.json")
    CACHE.mkdir(parents=True,exist_ok=True)
    native=Native(device=DEVICE)
    for panel in ("cross22","foil"):
        blocks,cases=[],[]
        for row in reg[panel]:
            if panel=="cross22":
                start=row["start"]
                with h5py.File(RAW/row["file"]) as f:
                    a=torch.from_numpy(np.stack([f[k][start:start+40,::2,::2] for k in ("u","v")]).astype("f4"))
                assert array_hash(a)==row["slice_sha256"]
                new=[(a,dict(file=row["file"],group=row["group"],start=start))]
            else:
                new=foil_fields(row)
            for block,case in new:
                assert block.shape==(2,40,32,64) and block.isfinite().all()
                cases.append(dict(**case,sha256=array_hash(block)))
                blocks.append(block)
        h,y=torch.stack(blocks).split(20,dim=2)
        b=predict_native(native,h.contiguous().to(DEVICE)).cpu()
        path=CACHE/f"{panel}.pt"
        torch.save((h.contiguous(),b,y.contiguous()),path)
        save_json(OUT/f"{panel}-cache.json",dict(cases=cases,sha256=digest(path),base_sha256=array_hash(b),
                    backbone=native.provenance()["checkpoint_sha256"],samples_per_window=1))
        print("cached",panel,len(cases),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["register","acquire"])
    args=p.parse_args()
    setup()
    register() if args.action=="register" else acquire()
