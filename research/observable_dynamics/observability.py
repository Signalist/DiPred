"""Offline label oracles and learned legal probes on disjoint development files."""
import pandas as pd
import torch
import torch.nn.functional as F
from .common import OUT,PREVIOUS,tape,Native,Forecast,panel,power,project,oracle_basis


def true_features(e):
    # All lag experiments have identical support (leads 5..20).
    k=torch.fft.rfft2(e)
    fy=torch.fft.fftfreq(32,device=e.device)[:,None]
    fx=torch.fft.rfftfreq(64,device=e.device)[None,:]
    low=torch.fft.irfft2(k*((fy**2+fx**2)<.125**2),s=e.shape[-2:])
    prev=e[:,:,3:-1]
    mask=torch.zeros_like(prev[:,:1,:1]);mask[...,::2,::2]=1
    sign=lambda a:a/(a.abs()+1e-20)
    phase=torch.fft.irfft2(sign(k[:,:,3:-1])*k[:,:,3:-1].abs().mean((-1,-2),keepdim=True),s=e.shape[-2:])
    # Independent fixed noise, unit empirical RMS of previous residual per example.
    gen=torch.Generator(device=e.device).manual_seed(810+len(e))
    noise=torch.randn(prev.shape,generator=gen,device=e.device)*prev.square().mean((1,2,3,4),keepdim=True).sqrt()
    return dict(previous=[prev],four=[e[:,:,s:16+s] for s in range(4)],low=[low[:,:,3:-1]],
                high=[prev-low[:,:,3:-1]],phase=[phase],noisy=[prev+noise],partial=[prev*mask],
                left=[prev*(torch.arange(64,device=e.device)<32)],right=[prev*(torch.arange(64,device=e.device)>=32)])


@torch.inference_mode()
def main():
    simple=Forecast("simple",42,None);best=Forecast("tile16_phase",42,None);native=Native()
    acc={};rows=[];bounds=[];eigen=None
    for role in ("fit","validation","calibration"):
        h,b,y,meta=panel(role)
        ids=[i for i in range(len(h)) if role!="fit" or i%29 in (0,4,8,12,16,20,24,28)]
        for j in range(0,len(ids),8):
            ix=ids[j:j+8]
            x,p,t=h[ix],b[ix],y[ix]
            base,early,late=tape(native,x)
            assert (base-p).abs().max()<5e-6
            s,_=simple.issue(x,p);c,_=best.issue(x,p)
            r=t-p;d=s-p;e=t-s
            f=e.transpose(1,2).flatten(2).double()
            if role=="fit":
                g=(f@f.mT).sum(0);eigen=g if eigen is None else eigen+g
            else:
                vec=torch.linalg.eigh(eigen)[1][:,-4:]
                for name,v in [("R",r),("D",d),("E",e),("after_CL",t-c)]:
                    flat=v.transpose(1,2).flatten(2).double()
                    temporal=((vec@(vec.T@flat)).reshape(len(v),20,2,32,64).transpose(1,2)).float()
                    fk=torch.fft.rfft2(v)
                    # Truth phase with legal amplitudes of SimpleRes D, or vice versa.
                    dk=torch.fft.rfft2(d)
                    phase=torch.fft.irfft2(fk/(fk.abs()+1e-20)*dk.abs(),s=v.shape[-2:])
                    terms=dict(mean=v.mean(2,keepdim=True),temporal4=temporal,true_phase=phase)
                    for rank in (2,4,12):
                        terms[f"history{rank}"]=project(v,oracle_basis(x,rank))
                    for kind,o in terms.items():
                        for i,(a,u) in enumerate(zip(power(v-o).tolist(),power(v).tolist())):
                            bounds.append(dict(role=role,file=meta[ix[i]]["file"],start=meta[ix[i]]["start"],
                                               signal=name,kind=kind,mse=a,uncorrected=u))
            anchor=x[:,:,-1:]
            loc=[p[:,:,4:]-anchor,d[:,:,4:]]
            history=[(x[:,:,q:q+1]-anchor).expand_as(loc[0]) for q in (0,9,15,18)]
            legal=dict(B=loc[:1],BD=loc,H=history,HBD=loc+history,
                       denoise=loc+history+[early[:,:,4:],late[:,:,4:]],
                       previous_issued=loc+history+[d[:,:,3:-1],p[:,:,3:-1]-anchor])
            oracles=true_features(e)
            designs={**legal,**{"oracle_"+k:legal["HBD"]+v for k,v in oracles.items()}}
            dst=e[:,:,4:].movedim(1,-1).reshape(-1,2).double()
            for kind,parts in designs.items():
                a=torch.cat(parts,1).movedim(1,-1).reshape(-1,2*len(parts)).double()
                a=F.pad(a,(0,1),value=.02)
                if role=="fit":
                    if kind not in acc: acc[kind]=[a.T@a,a.T@dst]
                    else: acc[kind][0].addmm_(a.T,a);acc[kind][1].addmm_(a.T,dst)
                else:
                    g,xy=acc[kind];coef=torch.linalg.solve(g+torch.diag(g.diag()*.001+1e-12),xy)
                    err=(a@coef-dst).reshape(len(x),16,32,64,2)
                    for i,ic in enumerate(ix):
                        for seg,sl in (("5-8",slice(0,4)),("9-20",slice(4,None))):
                            rows.append(dict(role=role,file=meta[ic]["file"],start=meta[ic]["start"],
                                             kind=kind,segment=seg,mse=float(err[i,sl].square().mean())))
    pd.DataFrame(rows).to_csv(OUT/"observability.csv.gz",index=False)
    pd.DataFrame(bounds).to_csv(OUT/"projection-oracles.csv.gz",index=False)


if __name__=="__main__": main()
