"""Source-only descriptive checks of temporal position and spatial transfer."""
import pandas as pd
import torch
from reliability.backbone import configure
from .data import OUT,panel,correction,simple
from .neural import FrameHead,geometry
from .screen import MODELS


@torch.inference_mode()
def positional():
    spec=simple(42);rows=[]
    h,b,y,cases=panel("calibration")
    d=torch.cat([correction(spec,x,p) for x,p in zip(h.split(8),b.split(8))])
    e=y-(b+d)
    g=geometry(e)
    # Farthest Re group in the registered ordering; all original lead positions preserved.
    other=[]
    for m in cases:
        eligible=[i for i,r in enumerate(cases) if r["group"]!=m["group"]]
        other.append(eligible[len(other)%len(eligible)])
    for arm in ("local","state","local_geom","state_geom","state_random"):
        model=FrameHead(arm).cuda()
        model.load_state_dict(torch.load(MODELS/f"neural-{arm}-42.pt")["model"])
        zs=[];ds=[]
        for x,p,r in zip(h.split(8),b.split(8),d.split(8)):
            out,latent=model(x,p,r)
            ds.append(out);zs.append(geometry(latent))
        z,issued=torch.cat(zs),torch.cat(ds)
        for mode,gg,dd in (("paired",g,issued),("other_file_same_leads",g[other],issued[other])):
            same=(z-gg).square().mean((1,2))
            mse=(e-dd).square().mean((1,2,3,4))
            for i,m in enumerate(cases):
                rows.append(dict(arm=arm,mode=mode,file=m["file"],start=m["start"],
                                 gram_mse=float(same[i]),mse=float(mse[i])))
    pd.DataFrame(rows).to_csv(OUT/"position-diagnostic.csv",index=False)


@torch.inference_mode()
def regional():
    spec=simple(42);coef={};rows=[]
    for role in ("fit","calibration"):
        h,b,y,meta=panel(role)
        totals={}
        for j in range(0,len(h),12):
            x,p,t=h[j:j+12],b[j:j+12],y[j:j+12]
            d=correction(spec,x,p)
            a=torch.cat([(x[:,:,:-1]-x[:,:,-1:]).flatten(1,2),(p-x[:,:,-1:]).flatten(1,2),d.flatten(1,2)],1)
            e=(t-(p+d)).flatten(1,2)
            for region,sl in (("left",slice(0,32)),("right",slice(32,64))):
                v=a[:,:,:,sl].movedim(1,-1).reshape(-1,118).double()
                u=e[:,:,:,sl].movedim(1,-1).reshape(-1,40).double()
                if role=="fit":
                    if region not in totals: totals[region]=[v.T@v,v.T@u]
                    else: totals[region][0].addmm_(v.T,v);totals[region][1].addmm_(v.T,u)
                else:
                    for src,w in coef.items():
                        power=(u-v@w).square().view(len(x),-1).mean(1)
                        base=u.square().reshape(len(x),-1).mean(1)
                        for i,m in enumerate(meta[j:j+len(x)]):
                            rows.append(dict(file=m["file"],start=m["start"],train_region=src,eval_region=region,
                                             mse=float(power[i]),simple=float(base[i])))
        if role=="fit":
            for src,(xx,xy) in totals.items():
                diag=xx.diagonal()
                coef[src]=torch.linalg.solve(xx+.02*(diag+1e-8*diag.max()).diag(),xy)
    pd.DataFrame(rows).to_csv(OUT/"region-transfer.csv",index=False)


if __name__=="__main__":
    configure();positional();regional()
