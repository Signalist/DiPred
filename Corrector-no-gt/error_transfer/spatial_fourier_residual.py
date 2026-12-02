"""Probe spatial phase in five-frame residual changes on frozen DiPred histories."""
import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .data import ROOT
from .residual_change import dataset

TAG="spatial_fourier_residual"
R=ROOT/"results"
PATCH=16
STEP=8
BANDS=((0,2),(2,4),(4,12))


def taper(x):
    s=torch.sin(torch.pi*(torch.arange(PATCH,device=x.device,dtype=x.dtype)+.5)/PATCH)
    return s[:,None]*s[None,:]


def analyze(x):
    """Tile a reflected field and use square-root Hann overlap for analysis and synthesis."""
    b,c,t,h,w=x.shape
    z=x.flatten(1,2)
    padded=F.pad(z,(STEP,STEP,STEP,STEP),mode="reflect")
    z=F.unfold(padded,PATCH,stride=STEP).transpose(1,2).reshape(b,-1,c,t,PATCH,PATCH)
    return torch.fft.rfft2(z*taper(x),norm="ortho")


def synthesize(z,h=32,w=64):
    b,n,c,t,_,_=z.shape
    f=torch.fft.irfft2(z,s=(PATCH,PATCH),norm="ortho")
    f=f*taper(f)
    f=F.fold(f.reshape(b,n,c*t*PATCH**2).transpose(1,2),(h+2*STEP,w+2*STEP),PATCH,stride=STEP)
    return f[:,:,STEP:-STEP,STEP:-STEP].unflatten(1,(c,t))


def band_masks(z):
    f=torch.fft.fftfreq(PATCH,device=z.device)*PATCH
    k=torch.fft.rfftfreq(PATCH,device=z.device)*PATCH
    rad=(f[:,None].square()+k[None,:].square()).sqrt()
    return torch.stack([(rad>=a)&(rad<b)&(rad>0) for a,b in BANDS])


def wave(z):
    return z-z.mean(2,keepdim=True)


def products(history,estimate,previous,driver,kind):
    # All available signals use the current history's actual raw and published forecast.
    disp=history[:,2:4]+history[:,4:6] if driver=="publish" else history[:,2:4]
    if kind=="delta_error":
        delta=estimate-previous
        source=disp
    else:
        delta=wave(estimate)
        source=wave(disp)
    return source,delta


def prepare(ds,driver,kind):
    x=ds["x"];e=ds["e"]
    for j in range(1,10):
        driver_,y=products(x[:,j],e[:,j],e[:,j-1],driver,kind)
        yield j,driver_,y


def estimate(ds,driver,kind):
    cov=energy=None
    cond=np.array([c[2] for c in ds["config"]["episodes"]])
    wt=torch.as_tensor([1/(cond==x).sum() for x in cond],device="cuda",dtype=torch.float64)
    for _,u,y in prepare(ds,driver,kind):
        a,b=(analyze(x) for x in (u,y))
        r=(b*a.conj()).mean((1,3)).to(torch.complex128)
        v=a.abs().square().mean((1,3)).double()
        z=(r*wt[:,None,None,None]).sum(0);d=(v*wt[:,None,None,None]).sum(0)
        cov=z if cov is None else cov+z
        energy=d if energy is None else energy+d
    # Source-estimated shared per-component spectral response, with shrinkage.
    return (cov/(energy+.05*energy.mean()+.00001)).to(torch.complex64)


def segment_rows(d,coeff,seed,driver,kind,role):
    out=[]
    cases=d["config"]["episodes"]
    groups={}
    for i,c in enumerate(cases):groups.setdefault(c[0],[]).append(i)
    perm=torch.arange(len(cases),device="cuda")
    for ids in groups.values():perm[ids]=torch.as_tensor(ids[1:]+ids[:1],device="cuda")
    for j,x,e in prepare(d,driver,kind):
        # Match phase and magnitude controls while holding the target and physical history fixed.
        for ids in torch.arange(len(x),device="cuda").split(12):
            u,y=(z[ids] for z in (x,e))
            a=analyze(u);b=analyze(y);mask=band_masks(a)
            wrong=analyze(x[perm[ids]])
            variants={"complex":a*coeff[:,None],"real":a*coeff[:,None].real,
                      "opposite":a*coeff[:,None].conj(),
                      "other_origin":a.abs()*wrong/(wrong.abs()+1.e-8)*coeff[:,None]}
            for k,p in variants.items():
                for i,band in enumerate(mask):
                    result=synthesize(p*band)
                    reduction=(2*y*result-result.square()).mean((1,2,3,4))
                    norm=y.square().mean((1,2,3,4))
                    phase_dot=(a*band*b.conj()).sum((1,2,3,4,5))
                    energy=(a.abs().square()*band).sum((1,2,3,4,5))*(b.abs().square()*band).sum((1,2,3,4,5))
                    magnitude=phase_dot.abs()/energy.clamp_min(1.e-18).sqrt()
                    direction=phase_dot.real/energy.clamp_min(1.e-18).sqrt()
                    den=d["mse"][ids,j]
                    vals=torch.stack((reduction,norm,magnitude,direction,den),1).cpu().tolist()
                    for idx,item in zip(ids.tolist(),vals):
                        name,o,re=cases[idx]
                        out.append(dict(file=name,origin=o,condition=re,t=20*j,seed=seed,role=role,driver=driver,
                                        kind=kind,mode=k,band=i,**dict(zip(("gain","target","coherence","alignment","base"),item))))
    return pd.DataFrame(out)


@torch.inference_mode()
def run(seed):
    fit,dev=(dataset(seed,r) for r in ("fit","dev"))
    stack=[];gains={}
    for driver in ("publish","native"):
        for kind in ("within_error","delta_error"):
            coeff=estimate(fit,driver,kind)
            for role,ds in (("fit",fit),("dev",dev)):
                stack.append(segment_rows(ds,coeff,seed,driver,kind,role))
            gains[driver+"_"+kind]=coeff.cpu()
    pd.concat(stack).to_csv(R/f"{TAG}_{seed}_probe.csv.gz",index=False)
    torch.save(gains,ROOT/"weights"/f"{TAG}_{seed}_probe.pt")
    print(seed,flush=True)


def summary():
    a=pd.concat([pd.read_csv(R/f"{TAG}_{seed}_probe.csv.gz") for seed in (42,7)])
    rows=[]
    cols=["gain","target","coherence","alignment","base"]
    for (seed,role,driver,kind,mode,band),d in a.groupby(["seed","role","driver","kind","mode","band"]):
        for lo,hi in ((21,40),(21,200),(161,200)):
            f=d[(d.t>=lo-1)&(d.t<hi)].groupby(["condition","file"])[cols].mean().groupby(level=0).mean()
            for c,r in [("equal_Re",f.mean()),*f.iterrows()]:
                rows.append(dict(seed=seed,role=role,driver=driver,kind=kind,mode=mode,band=band,lo=lo,hi=hi,condition=c,
                                 gain_pp=100*r.gain/r.base,explained_pct=100*r.gain/r.target,
                                 coherence=r.coherence,signed_alignment=r.alignment))
    q=pd.DataFrame(rows);q.to_csv(R/f"{TAG}_probe_summary.csv",index=False)
    print(q.query('role=="dev" and condition=="equal_Re" and lo==21 and hi==200 and mode in ["complex","real"]')
          [["seed","driver","kind","mode","band","gain_pp","explained_pct"]].round(3).to_string(index=False))


if __name__=="__main__":
    from reliability.backbone import configure
    configure()
    p=argparse.ArgumentParser();p.add_argument("task",choices=("probe","summary"))
    a=p.parse_args()
    if a.task=="probe":
        for seed in (42,7):run(seed)
    else:summary()
