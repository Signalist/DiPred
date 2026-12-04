"""Locked forecasts from archived raw issues. All outputs precede the next HDF5 read."""
import hashlib
from pathlib import Path
import shutil
import tempfile
import h5py
import numpy as np
import pandas as pd
import torch
from .common import (PRIMARY,OUT,WEIGHTS,WORK,PRIOR,CACHE,RAW,SEEDS,components,physical_weights,
                     previous,configure,field,fingerprint,layout,rows,digest,loadjson,patch,pixels)
from .matched import readout
from .innovation import predict,flow

def load_models(back):
    lock=loadjson(OUT/"lock.json")["weights"];models={}
    for name,sha in lock.items():
        if not name.startswith(back+"-"):continue
        path=WEIGHTS/name;assert digest(path)==sha
        model=torch.load(path,map_location="cuda");models[model["method"]]=model
    own=models["innovation40"]
    models["g0"]=dict(own,method="g0")
    for other in PRIMARY:
        if other==back:continue
        name=other+"-innovation40.pt";assert digest(WEIGHTS/name)==lock[name]
        donor=torch.load(WEIGHTS/name,map_location="cuda")
        t=donor["transfer"].clone();t[0]*=donor["scale"]/own["scale"]
        models["from_"+other]=dict(own,transfer=t)
    return models

def forecast(models,h,b,prior_b=None,prior_h=None):
    if prior_b is None:return {name:b for name in models}
    r=h-prior_b;issued={}
    for name,w in models.items():
        if "aux" in w:d=predict(w,h,b,r)
        else:d=readout(w,h,b,residual=r,earlier_observation=prior_h,previous_prediction=prior_b)
        issued[name]=b+d
    return issued

def reference_labels():
    names={"raw":"raw","base_none":"spatial_none-0-ridge","base_full":"spatial_r-0-ridge","ols":"spatial_r-0-ols"}
    for kind in ("joint","warm","attention","none"):
        for seed in SEEDS:names[f"old_{kind}_{seed}"]=f"{kind}-{seed}-confirm"
    return names

def metrics(p,y,names):
    p=p.double();err=y.double()-p;mean=err.mean(2,keepdim=True)
    power=lambda a:a.square().mean((-1,-2))
    result=dict(mse=power(err),mean=power(mean),dynamic=power(err-mean),
                increment=power(torch.diff(err,dim=2,prepend=torch.zeros_like(err[:,:,:1]))))
    for key,name in [("raw","raw"),("none","base_none"),("full","base_full"),("g0","g0")]:
        i=names.index(name);v=err[i:i+1];d=p-p[i:i+1]
        a=(2*v*d).mean((-1,-2));q=power(d);result["A_"+key]=a;result["Q_"+key]=q
        if key=="none":
            vm=v.mean(2,keepdim=True);dm=d.mean(2,keepdim=True)
            for suffix,l,r in [("mean",vm,dm),("dynamic",v-vm,d-dm)]:
                result["A_"+suffix]=(2*l*r).mean((-1,-2));result["Q_"+suffix]=power(r)
        assert (a-q-(power(v)-result["mse"])).abs().max()<1e-10
    array=torch.stack([t.expand_as(result["mse"]) for t in result.values()],-1).cpu().numpy()
    return pd.DataFrame(array.reshape(-1,len(result)),columns=list(result))

def panel(role,back):
    models=load_models(back);base=reference_labels();keys=list(base)+list(models)
    tickets=pd.read_csv(PRIOR/f"issues-{role}-{back}.csv.gz").set_index(["file","window"])
    dest=WORK/"issued"/role/back;dest.mkdir(parents=True,exist_ok=True)
    ck=previous(back);physical=[x.cuda() for x in physical_weights(ck)];wr=physical[2]
    frame=[];receipts=[];edges=[];parts=[];max_id=0.;replay=[]
    for row in rows(role):
        file=row["file"];start,n=layout(role,row)
        historical=CACHE/"issued"/role/back/(file+".npy")
        path=historical if historical.is_file() else WORK/"references"/role/back/(file+".npy")
        old=np.load(path,mmap_mode="r")
        labels=tickets.loc[(file,1),"methods"].split();idx=[labels.index(k) for k in base.values()]
        if path!=historical:idx=list(range(len(base)))
        cov=torch.zeros(360,80,dtype=torch.float64,device="cuda")
        partcov=torch.zeros(4,4,dtype=torch.float64,device="cuda");pcross=partcov.new_zeros(4)
        count=0;flow_bounds=loadjson(OUT/f"cost-{back}.json")["flow_bounds"]
        with tempfile.TemporaryDirectory() as td,h5py.File(RAW/file) as src:
            archive=np.lib.format.open_memmap(Path(td)/"issued.npy",mode="w+",dtype="float32",shape=(n,len(keys),2,20,32,64))
            h=field(src,start)[None].cuda();prior_b=prior_h=None
            for j in range(n):
                ticket=tickets.loc[(file,j+1)]
                assert ticket.methods.split()==labels and ticket.history==fingerprint(h)
                b0=torch.from_numpy(old[j,idx].copy()).cuda()
                b=b0[:1];assert ticket.raw==fingerprint(b)
                predictions=forecast(models,h,b,prior_b,prior_h)
                p=torch.cat([b0]+list(predictions.values()))
                assert torch.isfinite(p).all()
                array=p.cpu().numpy();archive[j]=array;archive.flush()
                receipts.append(dict(file=file,window=j+1,history=ticket.history,raw=ticket.raw,
                    published=hashlib.sha256(array).hexdigest(),models=" ".join(keys)))
                y=field(src,start+(j+1)*20)[None].cuda()
                full=p[keys.index("base_full"):keys.index("base_full")+1]
                none=p[keys.index("base_none"):keys.index("base_none")+1]
                error=y-b
                max_id=max(max_id,float((error-((full-b)+(y-full))).abs().max()))
                if j:
                    r=h-prior_b
                    source=components(h,b,r,physical)
                    reconstruction=sum(source)
                    replay.append([float((reconstruction-(full-b)).abs().max()),
                                   float((predictions["full"]-full).abs().max()),
                                   float((predictions["none"]-none).abs().max())])
                    stacked=torch.stack(source).reshape(4,-1)
                    partcov+=stacked@stacked.T;pcross+=stacked@error.double().flatten()
                    future=torch.cat([pixels(y.double()-none),pixels(full.double()-none)],1)
                    cov+=patch(r.flatten(1,2).double()).T@future;count+=2048
                else:assert torch.equal(p,b.expand_as(p))
                t=metrics(p,y,keys)
                t["model"]=np.repeat(keys,40);t["channel"]=np.tile(np.repeat(["u","v"],20),len(keys))
                t["lead"]=np.tile(np.arange(1,21),len(keys)*2)
                frame.append(t.assign(file=file,re=row["re"],window=j+1,flow_bin=int(np.searchsorted(flow_bounds,float(flow(h))))))
                prior_b=b.clone();prior_h=h;h=y
            target=dest/(file+".npy");shutil.copyfile(Path(td)/"issued.npy",target)
        # Signed allocation to R-path locations: sum to the path's A and its share of total Q.
        w=wr.reshape(40,360).T
        edge=torch.stack([2*w*cov[:,:40]/count,w*cov[:,40:]/count],-1).reshape(2,20,9,2,20,2).cpu().numpy()
        ix=np.indices(edge.shape[:-1]).reshape(5,-1).T
        e=pd.DataFrame(ix,columns=["old_channel","old_lead","offset","future_channel","future_lead"])
        e["old_lead"]+=1;e["future_lead"]+=1;e["A"]=edge[...,0].reshape(-1);e["Q_share"]=edge[...,1].reshape(-1)
        edges.append(e.assign(file=file))
        for i,label in enumerate(("history","backbone","residual","intercept")):
            parts.append(dict(file=file,part=label,power=float(partcov[i,i]/(count*40)),A_vs_raw=float(2*pcross[i]/(count*40)),
                    Q_share=float(partcov[i].sum()/(count*40)),**{"cross_"+str(k):float(v/(count*40)) for k,v in enumerate(partcov[i])}))
        print("scored",role,back,file,flush=True)
    assert max_id<1e-6
    pd.DataFrame(receipts).to_csv(OUT/f"issues-{role}-{back}.csv.gz",index=False)
    pd.DataFrame(parts).to_csv(OUT/f"components-{role}-{back}.csv",index=False)
    pd.concat(edges).to_csv(OUT/f"connections-{role}-{back}.csv.gz",index=False,float_format="%.9g")
    pd.concat(frame,ignore_index=True).to_csv(OUT/f"frames-{role}-{back}.csv.gz",index=False,float_format="%.10g",
              compression={"method":"gzip","compresslevel":2})
    from .common import write_json
    write_json(OUT/f"replay-{role}-{back}.json",dict(max_R_identity=max_id,physical_max=max(x[0] for x in replay),
              refit_full_max=max(x[1] for x in replay),refit_none_max=max(x[2] for x in replay)))
if __name__=="__main__":
    configure()
    with torch.inference_mode():
        for b in PRIMARY:
            for role in ("dev","test"):panel(role,b)
