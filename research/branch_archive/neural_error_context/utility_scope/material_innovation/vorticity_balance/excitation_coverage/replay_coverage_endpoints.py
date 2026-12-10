"""Rebuild one released postprocessor from selected historical archive rows only."""
import argparse
import collections
import io
import math
import pickle
import struct
from hashlib import sha256
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acquire import CACHE,fingerprint,save,take_source
from acquire_poitiers import sha_file,write
from build_issue import aux_full,short_forecasts
from cylinder_data import BASE,HISTORY
from excitation_data import ROOT
from history_basis import native_defaults
from issue_broader_settings import REGISTER
from issue_prospective_band import Forecaster,TIMES
from native_components_history import SEEDS
from projected_phase import short_issues
from run_innovations import read_json
from train_prefix import configure

OUT=ROOT/"endpoints"
SOURCE=ROOT.parent/"calibrated_transfer"
ARCHIVE=Path("/tmp/dipred-calibrated-transfer-v1")


class TensorIndex(pickle.Unpickler):
    """Resolve only the storage descriptors and tensor layout, without acquiring values."""
    def find_class(self, module, name):
        if (module,name)==("torch._utils","_rebuild_tensor_v2"):
            return lambda storage,offset,shape,strides,*extra:(storage,offset,shape,strides)
        if (module,name)==("torch","FloatStorage"):
            return "float32"
        if (module,name)==("collections","OrderedDict"):
            return collections.OrderedDict
        raise pickle.UnpicklingError(f"unsupported archive descriptor: {module}.{name}")

    def persistent_load(self, request):
        kind,dtype,key,device,count=request
        assert kind=="storage" and dtype=="float32" and str(key).isdigit() and count>0 and device=="cpu"
        return key,count


def select_tensor(binary,bundle,root,entry,indices):
    (key,count),offset,shape,strides=entry
    assert tuple(shape[1:])==(2,20,32,64) and strides[0]==math.prod(shape[1:])
    assert tuple(strides)==(81920,40960,2048,64,1)
    data=bundle.getinfo(root+"/data/"+key)
    assert data.compress_type==zipfile.ZIP_STORED and data.file_size==4*count
    binary.seek(data.header_offset)
    signature,_,_,codec,*_,fname,extra=struct.unpack("<IHHHHHIIIHH",binary.read(30))
    assert signature==0x04034B50 and codec==0
    start=data.header_offset+30+fname+extra
    values=[]
    for n in indices:
        length=4*strides[0]
        position=4*(offset+n*strides[0])
        assert 0<=n<shape[0] and position+length<=data.file_size
        binary.seek(start+position)
        payload=binary.read(length)
        assert len(payload)==length
        values.append(np.frombuffer(payload,dtype="<f4").copy().reshape(shape[1:]))
    return torch.from_numpy(np.stack(values))


def source_matrix():
    source=read_json(SOURCE/"issue.json")
    names={r["file"] for r in read_json(REGISTER)["cases"]}
    path=ARCHIVE/source["issued_path"]
    ledger=SOURCE/"issued.csv"
    assert sha_file(ledger)==source["observation_ledger_sha256"]
    accepted=pd.read_csv(ledger).file.isin(names).to_numpy()
    inds=np.flatnonzero(accepted).tolist()
    assert len(inds)==48 and len(names)==12
    with zipfile.ZipFile(path) as a,path.open("rb") as handle:
        pickle_name=next(n for n in a.namelist() if n.endswith("/data.pkl"))
        root=pickle_name.rsplit("/",1)[0]
        metadata=a.read(pickle_name)
        template=TensorIndex(io.BytesIO(metadata)).load()
        assert (np.array([r["file"] for r in template["rows"]])==pd.read_csv(ledger).file.to_numpy()).all()
        pick={k:select_tensor(handle,a,root,entry,inds) for k,entry in
              (("x",template["x"]),*((k,template["prediction"][k]) for k in (BASE,HISTORY,"native","simple_refit",
                   "strong_direct","ordinary_ridge","empirical","fforma6","prior_final")))}
    rows=[template["rows"][i] for i in inds]
    for j,r in enumerate(rows):
        assert fingerprint(pick["x"][j])==r["x_sha256"] and fingerprint(pick["native"][j])==r["native_sha256"]
    return rows,pick,dict(ledger=sha_file(ledger),published_receipt=sha_file(SOURCE/"issue.json"),
                          descriptor_sha256=sha256(metadata).hexdigest(),selected_positions=inds)


@torch.no_grad()
def replay(f,x,center,native,rate):
    native_defaults()
    grid=pd.DataFrame(dict(rate=[rate]*len(x),dx=f.spatial.dx,dy=f.spatial.dy,dt=.02*rate))
    with torch.enable_grad():
        endpoint=f.history_spatial.engine.run(x)
        history=f.history_spatial.predict(x,endpoint,grid)
        strict={s:a.pure_history(x,rate) for s,a in f.seed.items()}
    assert f.history_spatial.engine.steps==[] and all(a.pure_history.spatial.engine.steps==[] for a in f.seed.values())
    past=short_forecasts(x,f.helper).cuda()
    aux=aux_full(x,f.helper).cuda()
    bank=dict(x=x,native=native,history_endpoint=endpoint,hindcast=short_issues(x,f.helper),**{BASE:center})
    values={}
    for s,a in f.seed.items():
        center_a=a.native_anchor(x,bank,grid,native,endpoint,history,rate)
        values[str(s)]=a.readout(x,center_a,strict[s],native,aux,past,grid,rate)
    return history,values


def issued():
    note=OUT/"issue.json"
    if note.exists():
        r=read_json(note)
        assert sha_file(CACHE/r["file"])==r["tensor"]
        return
    rows,q,source=source_matrix()
    f=Forecaster()
    refs={"full_ensemble":torch.empty_like(q["native"]),"strict_full_ensemble":torch.empty_like(q["native"])}
    audit=[]
    for rate in (1,2):
        group=[i for i,r in enumerate(rows) if r["rate"]==rate]
        for j in range(0,len(group),4):
            sel=group[j:j+4]
            x,center,native=(q[v][sel].cuda().contiguous() for v in ("x",BASE,"native"))
            h,res=replay(f,x,center,native,rate)
            assert not f.spatial.engine.steps
            assert float((h-q[HISTORY][sel].cuda()).square().mean().sqrt())<5e-4
            for a,b in (("full_ensemble","full"),("strict_full_ensemble","strict_full")):
                refs[a][sel]=torch.stack([res[str(s)][b] for s in SEEDS]).mean(0)
    for rate in (1,2):
        j=next(i for i,r in enumerate(rows) if r["rate"]==rate)
        x=q["x"][j:j+1].cuda().contiguous()
        shared,values=f(x,rate)
        assert f.spatial.engine.steps==TIMES and f.spatial.engine.reference.denoises==4
        current={"native":shared["native"]}
        current.update({a:torch.stack([values[str(k)][b] for k in SEEDS]).mean(0)
                        for a,b in (("full_ensemble","full"),("strict_full_ensemble","strict_full"))})
        for a in current:
            expected=(q if a=="native" else refs)[a][j:j+1]
            rms=float((current[a]-expected).square().mean().sqrt())
            assert rms<.0002,(a,rate,rms)
            audit.append(dict(file=rows[j]["file"],rate=rate,arm=a,rms=rms,native_denoises=4 if a=="native" else 0))
    refs.update({k:v for k,v in q.items() if k not in ("x",BASE,HISTORY)})
    dest=CACHE/f"dipred-coverage-endpoints-{sha_file(__file__)[:16]}-issued.pt"
    save(dict(x=q["x"],refs=refs,rows=rows),dest)
    parity=OUT/"online.csv"
    pd.DataFrame(audit).to_csv(parity,index=False)
    write(note,dict(code=sha_file(__file__),protocol=sha_file(ROOT/"REPLAY_PROTOCOL.md"),registration=sha_file(REGISTER),file=dest.name,
        tensor=sha_file(dest),source=source,windows=48,replay_denoises=0,audit_denoises=8,target_values_read=0,new_confirmation_opened=0,
        products={parity.name:sha_file(parity)}))


def target():
    note=read_json(OUT/"issue.json")
    path=CACHE/note["file"]
    assert sha_file(path)==note["tensor"] and note["target_values_read"]==0
    out=OUT/"target.json"
    if out.is_file():
        assert read_json(out)["tensor"]==sha_file(CACHE/read_json(out)["file"])
        return
    original=read_json(SOURCE/"target.json")
    ledger=SOURCE/"target_ledger.csv"
    assert sha_file(ledger)==original["ledger_sha256"]
    law=pd.read_csv(ledger).set_index(["file","boundary","rate"])
    z=torch.load(path,map_location="cpu",weights_only=False)
    parts,rows=[],[]
    for r in read_json(REGISTER)["cases"]:
        y,meta=take_source(dict(r,ends=r["prior_endpoints"]),"target")
        parts.append(y)
        rows.extend(meta)
        for v,m in zip(y,meta):
            idx=(m["file"],m["boundary"],m["rate"])
            assert fingerprint(v)==law.loc[idx,"target_sha256"]
    keys=("file","boundary","rate","group","time_first_target","time_last_target")
    assert all(tuple(r[k] for k in keys)==tuple(p[k] for k in keys) for r,p in zip(z["rows"],rows))
    dest=CACHE/f"dipred-coverage-endpoints-{sha_file(__file__)[:16]}-target.pt"
    save(dict(y=torch.cat(parts),rows=rows),dest)
    write(out,dict(issue=sha_file(OUT/"issue.json"),file=dest.name,tensor=sha_file(dest),old_labels=original["ledger_sha256"],
        target_windows=48,exact_old_content_parity=True,new_confirmation_opened=0))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("issue","target"))
    values=p.parse_args()
    configure()
    OUT.mkdir(parents=True,exist_ok=True)
    if values.action=="issue":
        issued()
    else:
        target()
