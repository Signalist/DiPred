"""Greedy source-supervised 20→200 readouts on their own simulated histories."""
import h5py
import numpy as np
import pandas as pd
import torch
from .data import BB,CACHE,OUT,PRIMARY,RAW,configure,digest,field,layout,predictor,rows,tape_file,write_json
from .rollout import ORIGINS

FOLDER=OUT/"rollout-weights"
RIDGES=(.0001,.01,1.)
MODES=("output_only","feedback")

def examples(role):
    grids=[];starts=[]
    for row in rows(role):
        w=torch.load(tape_file(role,row["file"]),map_location="cpu")["w"]
        offset=len(grids)
        starts.extend(offset+i for i in range(0,len(w)-10,2))
        grids.extend(list(w))
    return torch.stack(grids).cuda(),torch.tensor(starts,device="cuda")

def inputs(h,b,mu,scale):
    last=h[:,:,-1:]
    return torch.cat([torch.ones_like(last[:,0]),((last-mu)/scale).squeeze(2),
                      ((h[:,:,:-1]-last)/scale).flatten(1,2),((b-last)/scale).flatten(1,2)],1)

def correct(h,b,coef,mu,scale):
    x=inputs(h,b,mu,scale)
    return b+torch.nn.functional.conv2d(x,coef.T[:,:,None,None]).reshape_as(b)*scale

@torch.inference_mode()
def train_paths(back):
    path=FOLDER/(back+".pt")
    if path.exists():return
    net=predictor(back);fit,ix=examples("fit");val,jx=examples("val")
    mu=torch.load(BB/"normalization.pt")["mean"].cuda()
    prior=torch.load(OUT/"linear-weights"/f"{back}-linear_none-0-ridge.pt")
    scale=prior["scale"]
    logs=[];best={};scores={}
    for mode in MODES:
        for ridge in RIDGES:
            coefs=[];history=fit[ix];vh=val[jx];total=0.
            for lead in range(1,11):
                raw=torch.cat([net(chunk) for chunk in history.split(12)])
                vraw=torch.cat([net(chunk) for chunk in vh.split(12)])
                g=torch.zeros(81,81,dtype=torch.float64,device="cuda")
                c=torch.zeros(81,40,dtype=torch.float64,device="cuda")
                for i in range(0,len(ix),12):
                    group=slice(i,i+12);b=raw[group]
                    x=inputs(history[group],b,mu,scale).permute(0,2,3,1).reshape(-1,81).double()
                    target=((fit[ix[group]+lead]-b)/scale).flatten(1,2).permute(0,2,3,1).reshape(-1,40).double()
                    g.addmm_(x.T,x);c.addmm_(x.T,target)
                penalty=torch.eye(81,device="cuda",dtype=g.dtype)*ridge*len(ix)*32*64
                penalty[0,0]=0.
                coef=torch.linalg.solve(g+penalty,c).float().contiguous()
                train_pred=torch.cat([correct(h,b,coef,mu,scale) for h,b in zip(history.split(12),raw.split(12))])
                val_pred=torch.cat([correct(h,b,coef,mu,scale) for h,b in zip(vh.split(12),vraw.split(12))])
                m=float((val[jx+lead]-val_pred).square().mean())
                logs.append(dict(back=back,mode=mode,ridge=ridge,block=lead,fit_origins=len(ix),val_origins=len(jx),
                     train_mse=float((fit[ix+lead]-train_pred).square().mean()),val_mse=m))
                total+=m/10;coefs.append(coef.cpu())
                history=train_pred if mode=="feedback" else raw
                vh=val_pred if mode=="feedback" else vraw
            if total<scores.get(mode,float("inf")):
                scores[mode]=total;best[mode]=dict(ridge=ridge,coefs=coefs,validation=total)
    ck=dict(scale=scale,mu=mu.cpu(),policies=best,back=back)
    pd.DataFrame(logs).to_csv(OUT/f"rollout-source-{back}.csv",index=False)
    torch.save(ck,path)
    print(back,scores,flush=True)

@torch.inference_mode()
def issue(h,net,ck):
    hs={k:h.clone() for k in MODES};issued={k:[] for k in ("raw",*MODES)}
    for step in range(10):
        raw=net(torch.cat([hs[k] for k in MODES])).chunk(2)
        issued["raw"].append(raw[0])
        for k,b in zip(MODES,raw):
            p=correct(hs[k],b,ck["policies"][k]["coefs"][step],ck["mu"],ck["scale"])
            issued[k].append(p)
            hs[k]=b if k=="output_only" else p
    return {k:torch.cat(v,dim=2) for k,v in issued.items()}

def evaluate(back,role):
    output=OUT/f"rollout-trained-{role}-{back}.csv.gz"
    if output.exists():return
    ck=torch.load(FOLDER/(back+".pt"),map_location="cuda");net=predictor(back)
    records=[];receipts=[]
    dest=CACHE/"rollout-trained"/role/back;dest.mkdir(exist_ok=True,parents=True)
    from .rollout import observed
    files=[r["file"] for r in rows(role)]
    for origin in ORIGINS:
        for i in range(0,len(files),6):
            group=files[i:i+6];h=torch.stack([observed(f,origin) for f in group]).cuda()
            issued=issue(h,net,ck)
            for j,f in enumerate(group):
                p=np.stack([v[j].cpu().numpy() for v in issued.values()])
                target=dest/f"{f}-{origin}.npy";np.save(target,p)
                receipts.append(dict(file=f,origin=origin,sha256=digest(target)))
                matched=CACHE/"rollout"/role/back/f"{f}-{origin}-20.npy"
                if matched.exists():np.testing.assert_array_equal(p[0],np.load(matched,mmap_mode="r")[0])
                with h5py.File(RAW/f) as src:
                    truth=torch.cat([field(src,origin+j) for j in range(20,201,20)],dim=1).numpy()
                e=np.square(p.astype(np.float64)-truth).mean((-2,-1))
                bad=(~np.isfinite(p)|(abs(p)>100*float(h[j].abs().max()))).any(axis=(-2,-1))
                for k,method in enumerate(issued):
                    for c,channel in enumerate(("u","v")):
                        records.append(pd.DataFrame(dict(file=f,origin=origin,method=method,channel=channel,
                                 lead=np.arange(1,201),mse=e[k,c],failed=bad[k,c])))
    pd.DataFrame(receipts).to_csv(OUT/f"rollout-trained-receipts-{role}-{back}.csv",index=False)
    pd.concat(records).to_csv(output,index=False,compression="gzip")

def main():
    configure();FOLDER.mkdir(exist_ok=True)
    for back in PRIMARY:train_paths(back)
    write_json(OUT/"rollout-trained-lock.json",{b:digest(FOLDER/(b+".pt")) for b in PRIMARY})
    records=[]
    for back in PRIMARY:
        for role in ("dev","test"):
            evaluate(back,role)
            p=pd.read_csv(OUT/f"rollout-trained-{role}-{back}.csv.gz")
            records.append(p.assign(back=back,role=role,block=(p.lead-1)//20+1))
    q=pd.concat(records)
    if not np.isfinite(q.mse).all():raise ValueError("Nonfinite long-horizon predictions")
    for label,keys in [("matrix",[]),("blocks",["block"]),("files",["file"])]:
        on=["role","back"]+keys
        u=q.groupby(on+["method"]).agg(mse=("mse","mean"),failed=("failed","sum")).reset_index()
        u=u.merge(u[u.method=="raw"][on+["mse"]].rename(columns={"mse":"raw"}),on=on)
        u["rho"]=100*(1-u.mse/u.raw);u.to_csv(OUT/f"rollout-trained-{label}.csv",index=False)

if __name__=="__main__":main()
