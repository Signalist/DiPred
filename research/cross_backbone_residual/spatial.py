"""Global least-squares solution for the same 3x3 convolution fitted by gradient descent."""
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from .data import ARMS,BB,OUT,Bank,configure,digest,write_json
from .linear import FOLDER,features,LinearHead
from .train import score

@torch.no_grad()
def run(back):
    fit=Bank("fit",back);val=Bank("val",back)
    mu=torch.load(BB/"normalization.pt")["mean"].cuda();s=fit.scale
    # Full normal equations, accumulated in float64. No sampling of pixels.
    size=1080
    G=torch.zeros(size,size,device="cuda",dtype=torch.float64)
    C=torch.zeros(size,80,device="cuda",dtype=torch.float64)
    sumx=G.new_zeros(size);sumy=G.new_zeros(80);n=0;start=time.perf_counter()
    for group in np.array_split(fit.warm,(len(fit.warm)+3)//4):
        h,b,m,mask=fit.inputs(group,1);y=fit.y[group]
        x=features(h,b,m,s,mu)[:,1:]
        x=F.unfold(F.pad(x,(1,1,1,1),mode="replicate"),3).transpose(1,2).reshape(-1,size).double()
        v=torch.cat([((y-b)/s).flatten(1,2),((y-mu)/s).flatten(1,2)],1)
        v=v.permute(0,2,3,1).reshape(-1,80).double()
        G.addmm_(x.T,x);C.addmm_(x.T,v);sumx+=x.sum(0);sumy+=v.sum(0);n+=len(x)
    mx=sumx.cpu().numpy()/n;my=sumy.cpu().numpy()/n
    gram=G.cpu().numpy()/n-np.outer(mx,mx);cross=C.cpu().numpy()/n-np.outer(mx,my)
    rows=[];best={};weights={}
    for d,kinds in [(720,["spatial_none"]),(1080,["spatial_r","spatial_state"])]:
        eigen,basis=np.linalg.eigh(gram[:d,:d])
        proj=basis.T@cross[:d]
        for ridge in (0.,.00001,.001,.01):
            inv=np.zeros_like(eigen)
            keep=eigen>eigen[-1]*1e-12 if ridge==0 else np.ones(len(eigen),dtype=bool)
            inv[keep]=1/(eigen[keep]+ridge)
            solution=basis@(inv[:,None]*proj)
            for kind in kinds:
                target=slice(40,None) if kind.endswith("state") else slice(0,40)
                coef=solution[:,target];intercept=my[target]-mx[:d]@coef
                ck=dict(back=back,kind=kind,seed=0,tag="ols",kernel=3,scale=s,mu=mu.cpu(),ridge=ridge,
                        coef=torch.from_numpy(np.vstack([intercept,coef])).float())
                net=LinearHead(ck).cuda()
                result=score(net,val,val.warm,0)
                rows.append(dict(role="val",kind=kind,back=back,ridge=ridge,n=len(val.warm),rank=int(keep.sum()),
                                 elapsed=time.perf_counter()-start,**result))
                if ridge==0:
                    p=FOLDER/f"{back}-{kind}-0-ols.pt";torch.save(ck,p);weights[p.name]=digest(p)
                if result["mse"]<best.get(kind,float("inf")):
                    best[kind]=result["mse"];ck["tag"]="ridge"
                    p=FOLDER/f"{back}-{kind}-0-ridge.pt";torch.save(ck,p);weights[p.name]=digest(p)
    for name in weights:
        ck=torch.load(FOLDER/name);net=LinearHead(ck).cuda();result=score(net,fit,fit.warm,0)
        rows.append(dict(role="fit_"+ck["tag"],kind=ck["kind"],back=back,ridge=ck["ridge"],n=len(fit.warm),
                         elapsed=time.perf_counter()-start,**result))
    pd.DataFrame(rows).to_csv(OUT/f"spatial-source-{back}.csv",index=False)
    print(back,n,best,time.perf_counter()-start,flush=True)
    return weights

if __name__=="__main__":
    configure()
    weights={}
    for b in ARMS:weights.update(run(b))
    write_json(OUT/"spatial-lock.json",weights)
