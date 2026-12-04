"""Publish full fields before revealing the target. Reset every independent trajectory."""
from collections import deque
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import h5py
import numpy as np
import pandas as pd
import torch
from .data import ARMS,OUT,CACHE,RAW,configure,digest,field,fingerprint,layout,loadjson,predictor,rows
from .train import WEIGHTS,restore,deployment
from .models import ResidualTS
from .linear import FOLDER,LinearHead

class Stream:
    def __init__(self,initial,file,backbone,models):
        self.h=initial.detach().clone()
        if self.h.shape!=(1,2,20,32,64):raise ValueError("Expected one 20-frame physical history")
        self.file=file;self.backbone=backbone;self.models=models
        self.past=deque(maxlen=8);self.raw=None;self.number=0
    @torch.no_grad()
    def predict(self):
        return {k:v.clone() for k,v in predict_group([self]).items()}
    def reveal(self,y):
        if self.raw is None:raise RuntimeError("No prediction to reveal")
        if y.shape!=self.h.shape or not torch.isfinite(y).all():raise ValueError("Invalid observation")
        err=y.detach()-self.raw
        self.past.appendleft(err.clone());self.h=y.detach().clone();self.raw=None
        return err

@torch.no_grad()
def predict_group(streams):
    # Group independent files only. The native forecast keeps the original batch-one geometry.
    first=streams[0]
    if any(s.raw is not None for s in streams):raise RuntimeError("Pending forecast")
    if any(s.models is not first.models or s.number!=first.number for s in streams):
        raise ValueError("Streams must share models and issuance number")
    for s in streams:s.raw=s.backbone(s.h).detach().clone()
    b=torch.cat([s.raw for s in streams]);h=torch.cat([s.h for s in streams])
    issued={"raw":b};buffers={}
    meta=[(s.file,s.number) for s in streams]
    for name,(model,seed) in first.models.items():
        if not first.past:
            issued[name]=b
            if isinstance(model,ResidualTS):issued[name+"_single"]=b
            continue
        depth=model.depth
        if depth not in buffers:
            count=min(depth,len(first.past))
            hist=[torch.cat([s.past[j] for s in streams]) for j in range(count)]
            memory=torch.stack(hist+[torch.zeros_like(b)]*(depth-count),1)
            mask=(torch.arange(depth,device=b.device)[None]<count).expand(len(h),-1)
            buffers[depth]=(memory,mask)
        d,one=deployment(model,(h,b,*buffers[depth]),meta,seed)
        issued[name]=b+d
        if one is not None:issued[name+"_single"]=b+one
    for s in streams:s.number+=1
    return issued

def details(fields,y,limit):
    p=fields.double();y=y.double()
    r=y-p[:1];d=p-p[:1];e=y-p
    rm=r.mean(2,keepdim=True);dm=d.mean(2,keepdim=True);em=e.mean(2,keepdim=True)
    spatial=lambda v:v.mean((-1,-2))
    power=lambda v:spatial(v.square())
    metrics=dict(mse=power(e),raw=power(r),A=spatial(2*r*d),Q=power(d),mean_mse=power(em),
        dynamic=power(e-em),A_mean=spatial(2*rm*dm),Q_mean=power(dm),A_dynamic=spatial(2*(r-rm)*(d-dm)),
        Q_dynamic=power(d-dm),increment=power(torch.diff(e,dim=2,prepend=torch.zeros_like(e[:,:,:1]))),
        failed=(~p.isfinite().all(-1).all(-1))|(p.abs().amax((-1,-2))>limit))
    shape=p.shape[:3]
    array=torch.stack([v.expand(shape) for v in metrics.values()],-1).cpu().numpy()
    return pd.DataFrame(array.reshape(-1,len(metrics)),columns=list(metrics))

def frame_paths(role,back):
    return [OUT/"frames"/f"{role}-{back}-{part}.csv.gz" for part in (1,2)]

def read_frames(role,back):
    return pd.concat([pd.read_csv(p) for p in frame_paths(role,back)],ignore_index=True)

@torch.no_grad()
def evaluate(back,role):
    lock=loadjson(OUT/"lock.json")
    dest=OUT/"frames";dest.mkdir(exist_ok=True)
    cache=CACHE/"issued"/role/back;cache.mkdir(exist_ok=True,parents=True)
    finals=frame_paths(role,back)
    if all(p.is_file() for p in finals):return
    models={}
    for name,sha in {**lock["weights"],**loadjson(OUT/"extension-lock.json")["weights"]}.items():
        if not name.startswith(back+"-"):continue
        p=WEIGHTS/name; assert digest(p)==sha
        ck=torch.load(p,map_location="cpu");models[p.stem[len(back)+1:]]=(restore(p),ck["seed"])
    for name,sha in {**loadjson(OUT/"linear-lock.json"),**loadjson(OUT/"spatial-lock.json")}.items():
        if name.startswith(back+"-"):
            p=FOLDER/name;assert digest(p)==sha
            models[p.stem[len(back)+1:]]=(LinearHead(torch.load(p)).cuda().eval(),0)
    net=predictor(back);frames=[];issues=[]
    group_size=6
    for offset in range(0,len(rows(role)),group_size):
        group=rows(role)[offset:offset+group_size]
        origin,n=layout(role,group[0])
        assert all(layout(role,row)==(origin,n) for row in group)
        with ExitStack() as ctx, TemporaryDirectory(prefix="dipred-issued-") as stage:
            files=[row["file"] for row in group]
            sources=[ctx.enter_context(h5py.File(RAW/f)) for f in files]
            streams=[Stream(field(src,origin)[None].cuda(),f,net,models) for src,f in zip(sources,files)]
            limits=[s.h.abs().max().item()*100 for s in streams]
            archives=[]
            for j in range(n):
                fields=predict_group(streams);names=list(fields);p=torch.stack(list(fields.values()))
                batch=p.transpose(0,1).contiguous().cpu().numpy()
                if not archives:
                    archives=[np.lib.format.open_memmap(Path(stage)/(f+".npy"),mode="w+",dtype="float32",
                               shape=(n,*batch.shape[1:])) for f in files]
                for i,(s,f,archive) in enumerate(zip(streams,files,archives)):
                    archive[j]=batch[i];archive.flush()
                    issues.append(dict(file=f,window=j+1,history=fingerprint(s.h),raw=sha256(batch[i,0]).hexdigest(),
                          issued=sha256(batch[i]).hexdigest(),methods=" ".join(names),start=origin+j*20))
                for i,(row,s,src) in enumerate(zip(group,streams,sources)):
                    y=field(src,origin+(j+1)*20)[None].cuda()
                    assert torch.equal(s.reveal(y),y-p[:1,i])
                    frame=details(p[:,i],y,limits[i])
                    frame["model"]=np.repeat(names,40);frame["channel"]=np.tile(np.repeat(["u","v"],20),len(names))
                    frame["lead"]=np.tile(np.arange(1,21),len(names)*2)
                    frames.append(frame.assign(file=row["file"],re=row["re"],aoa=row["aoa"],window=j+1))
            for f in files:
                tmp=cache/(f+".part")
                shutil.copyfile(Path(stage)/(f+".npy"),tmp);tmp.replace(cache/(f+".npy"))
                print("scored",role,back,f,len(models),flush=True)
    pd.DataFrame(issues).to_csv(OUT/f"issues-{role}-{back}.csv.gz",index=False)
    all_frames=pd.concat(frames,ignore_index=True)
    for final,files in zip(finals,np.array_split(sorted(all_frames.file.unique()),2)):
        tmp=final.with_suffix(".tmp")
        all_frames[all_frames.file.isin(files)].to_csv(tmp,index=False,float_format="%.9g",
            compression={"method":"gzip","compresslevel":3,"mtime":0})
        tmp.replace(final)

if __name__=="__main__":
    import sys
    configure()
    for back in sys.argv[1:] or ARMS:
        for role in ("dev","test"):evaluate(back,role)
