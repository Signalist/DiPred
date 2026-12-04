"""Supervised 20→200 reference that predicts the entire physical field from the initial history."""
import h5py
import numpy as np
import pandas as pd
import torch
from .data import CACHE,OUT,RAW,configure,digest,field,rows
from .long_fit import FOLDER,RIDGES,examples
from .rollout import ORIGINS,observed

def features(h,mu,scale):
    last=h[:,:,-1:]
    return torch.cat([torch.ones_like(last[:,0]),((last-mu)/scale).squeeze(2),
                      ((h[:,:,:-1]-last)/scale).flatten(1,2)],1)

def predict(h,coef,mu,scale):
    x=features(h,mu,scale)
    y=torch.nn.functional.conv2d(x,coef.T[:,:,None,None])
    return mu+y.reshape(len(h),2,200,32,64)*scale

@torch.inference_mode()
def main():
    configure();FOLDER.mkdir(exist_ok=True)
    fit,ix=examples("fit");val,jx=examples("val")
    mu=fit[ix].mean((0,2,3,4),keepdim=True)
    h=fit[ix];scale=float((h-h[:,:,-1:]).square().mean().sqrt());del h
    g=torch.zeros(41,41,dtype=torch.float64,device="cuda")
    c=torch.zeros(41,400,dtype=torch.float64,device="cuda")
    def future(grid,idx):
        return torch.cat([grid[idx+i] for i in range(1,11)],dim=2)
    for idx in ix.split(6):
        x=features(fit[idx],mu,scale).permute(0,2,3,1).reshape(-1,41).double()
        y=((future(fit,idx)-mu)/scale).flatten(1,2).permute(0,2,3,1).reshape(-1,400).double()
        g.addmm_(x.T,x);c.addmm_(x.T,y)
    scores=[];low=float("inf")
    for lam in RIDGES:
        penalty=torch.eye(41,device="cuda",dtype=g.dtype)*lam*len(ix)*32*64
        penalty[0,0]=0.;coef=torch.linalg.solve(g+penalty,c).float().contiguous()
        result={}
        for role,grid,ids in [("fit",fit,ix),("val",val,jx)]:
            total=0.
            for idx in ids.split(6):
                p=predict(grid[idx],coef,mu,scale)
                total+=float((p-future(grid,idx)).square().mean())*len(idx)
            result[role]=total/len(ids)
        scores.append(dict(ridge=lam,fit_mse=result["fit"],validation_mse=result["val"]))
        if result["val"]<low:
            low=result["val"];best=coef.clone()
            torch.save(dict(coef=best.cpu(),mu=mu.cpu(),scale=scale,ridge=lam),FOLDER/"direct_200.pt")
    pd.DataFrame(scores).to_csv(OUT/"rollout-direct-source.csv",index=False)
    del fit,val
    totals=[]
    for role in ("dev","test"):
        rec=[];receipt=[]
        dest=CACHE/"rollout-direct"/role;dest.mkdir(parents=True,exist_ok=True)
        for row in rows(role):
            f=row["file"]
            for start in ORIGINS:
                yhat=predict(observed(f,start)[None].cuda(),best,mu,scale)[0].cpu().numpy()
                file=dest/f"{f}-{start}.npy";np.save(file,yhat)
                sha=digest(file)
                with h5py.File(RAW/f) as src:
                    y=np.concatenate([field(src,start+j).numpy() for j in range(20,201,20)],axis=1)
                # Re-read the saved physical prediction when scoring.
                saved=np.load(file);assert np.array_equal(saved,yhat) and digest(file)==sha
                err=np.square(saved.astype(np.float64)-y).mean((-2,-1))
                limit=float(observed(f,start).abs().max())*100
                bad=(~np.isfinite(saved)|(abs(saved)>limit)).any(axis=(-2,-1))
                receipt.append(dict(file=f,origin=start,sha256=sha))
                for i,chan in enumerate(("u","v")):
                    rec.append(pd.DataFrame(dict(file=f,origin=start,channel=chan,lead=np.arange(1,201),mse=err[i],failed=bad[i])))
        q=pd.concat(rec);q.to_csv(OUT/f"rollout-direct-{role}.csv.gz",index=False)
        pd.DataFrame(receipt).to_csv(OUT/f"rollout-direct-receipts-{role}.csv",index=False)
        totals.append(dict(role=role,mse=q.mse.mean(),failed=q.failed.sum(),files=q.file.nunique(),origins=len(receipt)))
    pd.DataFrame(totals).to_csv(OUT/"rollout-direct-matrix.csv",index=False)

if __name__=="__main__":main()
