"""Publish full fields before revealing the target. Reset every independent trajectory."""
from collections import deque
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
        if self.raw is not None:raise RuntimeError("Pending forecast")
        b=self.backbone(self.h);self.raw=b.detach().clone()
        issued={"raw":b.clone()}
        for name,(model,seed) in self.models.items():
            if not self.past:
                issued[name]=b.clone()
                if isinstance(model,ResidualTS):issued[name+"_single"]=b.clone()
                continue
            seen=list(self.past)[:model.depth]
            memory=torch.stack(seen+[torch.zeros_like(b)]*(model.depth-len(seen)),1)
            mask=torch.arange(model.depth,device=b.device)[None]<len(seen)
            d,single=deployment(model,(self.h,b,memory,mask),[(self.file,self.number)],seed)
            issued[name]=b+d
            if single is not None:issued[name+"_single"]=b+single
        self.number+=1
        return issued
    def reveal(self,y):
        if self.raw is None:raise RuntimeError("No prediction to reveal")
        if y.shape!=self.h.shape or not torch.isfinite(y).all():raise ValueError("Invalid observation")
        err=y.detach()-self.raw
        self.past.appendleft(err.clone());self.h=y.detach().clone();self.raw=None
        return err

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
    for row in rows(role):
        file=row["file"];origin,n=layout(role,row)
        with h5py.File(RAW/file) as src:
            h=field(src,origin)[None].cuda()
            stream=Stream(h,file,net,models);limit=h.abs().max().item()*100
            archive=None
            for j in range(n):
                hist=fingerprint(stream.h)
                preds=stream.predict();names=list(preds);p=torch.cat(list(preds.values()))
                if archive is None:archive=np.lib.format.open_memmap(cache/(file+".npy"),mode="w+",dtype="float32",shape=(n,*p.shape))
                archive[j]=p.cpu().numpy();archive.flush()
                issues.append(dict(file=file,window=j+1,history=hist,raw=fingerprint(p[0]),issued=fingerprint(p),
                              methods=" ".join(names),start=origin+j*20))
                y=field(src,origin+(j+1)*20)[None].cuda()
                r=stream.reveal(y)
                assert torch.equal(r,y-p[:1])
                f=details(p,y,limit)
                f["model"]=np.repeat(names,40);f["channel"]=np.tile(np.repeat(["u","v"],20),len(names))
                f["lead"]=np.tile(np.arange(1,21),len(names)*2)
                frames.append(f.assign(file=file,re=row["re"],aoa=row["aoa"],window=j+1))
        print("scored",role,back,file,len(models),flush=True)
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
