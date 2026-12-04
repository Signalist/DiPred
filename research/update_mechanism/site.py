"""One complete-field bias control and a supervised temporal readout of precisely the same prefix."""
import sys
import time
import torch
import pandas as pd
from .common import package,columns,OUT,configure,write_json,CFG,CACHE

def stats(back,role):
    out={}
    for file,h,b,p,y in package(back,role):
        e=columns(y[1:]-p[1:]).double()
        n=torch.arange(len(e),device=e.device)[:,None,None]
        support=torch.cat([torch.zeros_like(e[:1]),e.cumsum(0)[:-1]])/(10+n)
        v=torch.cat([support,e],2)
        out[file]=v.transpose(1,2)@v/2048
    return out

def main():
    start=time.perf_counter()
    fit=stats("dipred","fit");val=stats("dipred","val")
    g=torch.stack([v.mean(0) for v in fit.values()]).mean(0)
    eye=torch.eye(40,device=g.device,dtype=g.dtype)
    maps={"site_field":eye}
    for lam in [.01,1.]:
        maps[str(lam)]=torch.linalg.solve(g[:40,:40]+lam*g[:40,:40].trace()/40*eye,g[:40,40:])
    records=[]
    for file,v in val.items():
        for name,w in maps.items():
            loss=(v[:,40:,40:].diagonal(dim1=1,dim2=2).sum(1)-
                  ((2*v[:,:40,40:]-v[:,:40,:40]@w)*w).sum((1,2)))/40
            records.append(dict(file=file,method=name,mse=float(loss.mean())))
    d=pd.DataFrame(records);d.to_csv(OUT/"site-validation.csv",index=False)
    scores=d.groupby("method").mse.mean()
    selected=scores.drop("site_field").idxmin()
    write_json(OUT/"site-lock.json",dict(ridge=float(selected),alpha=maps[selected].tolist(),
        seconds=time.perf_counter()-start,validation=scores.to_dict(),
        trigger="Previously validated free/full online versus rank one and trajectory-local site offset; expand only the spatial bias output, same prefix and number of feedback events."))
    print("site source validation",scores.to_dict(),flush=True)

if __name__=="__main__":
    configure()
    with torch.inference_mode():main()
