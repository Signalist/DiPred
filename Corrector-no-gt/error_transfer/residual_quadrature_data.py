"""Measure the signed residual components parallel and in quadrature to one issued velocity waveform."""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F

from flow import CHECKPOINT, Native, sha
from .contrast_evolution_score import load
from .data import CACHE, ROOT, Episodes, groups
from .full_residual import draw
from .full_residual_train import atomic_save
from .residual_change_data import segments
from .simple_res_dynamics import SCALE
from .spatial_contrast_projection import candidates

TAG="residual_quadrature"
R=ROOT/"results"
MODES=("released","innovation")


def quadrature(z):
    """Hilbert transform along physical time, with DC and Nyquist terms set to zero."""
    coeff=torch.fft.rfft(z,dim=2)
    phase=coeff.new_full((coeff.size(2),),-1j)
    phase[0]=phase[-1]=0
    return torch.fft.irfft(coeff*phase[None,None,:,None,None],n=z.size(2),dim=2)


def carrier(q,policy,seed_wave="released"):
    x=q if seed_wave=="released" else policy
    wave=x-x.mean(2,keepdim=True)
    a=wave/(wave.square().mean(2,keepdim=True)+.12**2).sqrt()
    return a,quadrature(a)


def fields(native,pool,h):
    point=draw(native,h)
    x,p=(h-native.mean)/native.std,(point-native.mean)/native.std
    q=(point+SCALE*pool(x,p)).contiguous()
    legal=torch.cat((x,(point-h)/SCALE,(q-point)/SCALE),1)
    return q,legal,torch.stack((q/SCALE,(point-h)/SCALE),1)


def paths(role,seed):
    name=f"{TAG}_{role}_{seed}"
    return CACHE/(name+".pt"),R/(name+"_manifest.json")


@torch.inference_mode()
def collect(native,ds,role,seed):
    pool,digest=load("dynamic",seed,native)
    cases=ds.cases(200,role,seed)
    if role=="fit":cases=[c for i,c in enumerate(cases) if i%4 in ((0,2) if seed==42 else (1,3))]
    f,manifest=paths(role,seed)
    cfg=dict(role=role,seed=seed,pool=digest,source=sha(Path(__file__)),backbone=sha(CHECKPOINT),
             cases=[(r["file"],r["start"],r["re"]) for r in cases],calls=40*len(cases))
    if f.exists() and manifest.exists():
        m=json.loads(manifest.read_text())
        assert m["config"]==json.loads(json.dumps(cfg)) and m["sha256"]==sha(f)
        return
    arrays=[[],[],[]];trace=[]
    def count(_,args):
        if not trace:assert args[0].count_nonzero()==0
        trace.append(int(args[1][0]))
    hook=native.net.net.register_forward_pre_hook(count)
    try:
        for batch in groups(cases,4):
            seq=ds.load(batch,200);h=seq[:,:,:20].contiguous()
            encoded=[[],[],[]]
            for i in range(10):
                trace.clear()
                h,x,z=fields(native,pool,h)
                assert trace==[99,66,33,0]
                y=seq[:,:,20+20*i:40+20*i]
                # Center before half-precision storage to preserve the weak time-varying carrier.
                z=z-z.mean(3,keepdim=True)
                physical=(y-h)/SCALE
                for a,v in zip(encoded,(segments(x),z,physical)):
                    a.append(v.half().cpu())
            for a,v in zip(arrays,encoded):a.append(torch.stack(v,1))
    finally:hook.remove()
    atomic_save(dict(config=cfg,x=torch.cat(arrays[0]),wave=torch.cat(arrays[1]),truth=torch.cat(arrays[2])),f)
    manifest.write_text(json.dumps(dict(config=cfg,sha256=sha(f)),indent=2)+"\n")
    print("collected",seed,role,len(cases),flush=True)


def data(role,seed):
    f,manifest=paths(role,seed)
    m=json.loads(manifest.read_text());assert m["sha256"]==sha(f)
    cache=torch.load(f,map_location="cpu")
    assert m["config"]==json.loads(json.dumps(cache["config"]))
    return {k:v.cuda() if torch.is_tensor(v) else v for k,v in cache.items()}


@torch.inference_mode()
def oracle(d,seed,role):
    rows=[];cases=d["config"]["cases"]
    for ids in torch.arange(len(cases),device="cuda").split(3):
        y=d["truth"][ids].flatten(0,1).float()
        e=(y-y.mean(2,keepdim=True)).double()
        q,p=d["wave"][ids].flatten(0,1).float().unbind(1)
        for name in MODES:
            u,v=(a.double() for a in carrier(q,p,name))
            for tile in (4,8):
                def reduce(x):return F.avg_pool2d(x.mean(2),tile)
                a,b,c=(reduce(z) for z in (u.square(),u*v,v.square()))
                y0,y1=(reduce(e*z) for z in (u,v))
                den=reduce(y.square().double())
                ev=reduce(e.square())
                for cap in (.25,1.):
                    baseline,_,phase=candidates((a,b,c,y0,y1),cap)
                    # Fitted chronological coefficients: use ten early truth frames on the left.
                    early=y[:,:,:10].double()
                    early=early-early.mean(2,keepdim=True)
                    i,j=(reduce(early*z[:,:,:10]) for z in (u,v))
                    # Intercept removes unknown velocity levels on each ten-frame half.
                    uh=u[:,:,:10]-u[:,:,:10].mean(2,keepdim=True)
                    vh=v[:,:,:10]-v[:,:,:10].mean(2,keepdim=True)
                    r,s,t=(reduce(z) for z in (uh.square(),uh*vh,vh.square()))
                    ridge=.04*(r+t)+.015
                    det=(r+ridge)*(t+ridge)-s.square()
                    k=((t+ridge)*i-s*j)/det
                    l=((r+ridge)*j-s*i)/det
                    k,l=k.clamp(-cap,cap),l.clamp(-cap,cap)
                    k0=(i/(r+ridge)).clamp(-cap,cap)
                    uh=u[:,:,10:]-u[:,:,10:].mean(2,keepdim=True)
                    vh=v[:,:,10:]-v[:,:,10:].mean(2,keepdim=True)
                    e2=y[:,:,10:]-y[:,:,10:].mean(2,keepdim=True)
                    u0,u1=(reduce(e2*z) for z in (uh,vh))
                    s0,s1,s2=(reduce(z) for z in (uh.square(),uh*vh,vh.square()))
                    fitted=2*(k*u0+l*u1)-k.square()*s0-2*k*l*s1-l.square()*s2
                    fitted_amp=2*k0*u0-k0.square()*s0
                    values=torch.stack([v.mean((1,2,3)) for v in (den,ev,baseline,phase,reduce(y[:,:,10:].double().square()),
                                                                    fitted_amp,fitted)],1).unflatten(0,(len(ids),10)).tolist()
                    for idx,ws in zip(ids.tolist(),values):
                        f,o,r=cases[idx]
                        for w,v0 in enumerate(ws):
                            rows.append(dict(seed=seed,role=role,mode=name,file=f,origin=o,condition=r,t=20*w,tile=tile,cap=cap,
                                             **dict(zip(("mse","wave","amp","phase","late","early_amp","early_phase"),v0))))
    return pd.DataFrame(rows)


def summary():
    frames=[pd.read_csv(R/f"{TAG}_oracle_{r}_{s}.csv.gz") for r in ("fit","dev") for s in (42,7)]
    rows=[]
    for (role,seed,mode,tile,cap),d in pd.concat(frames).groupby(["role","seed","mode","tile","cap"]):
        for lo,hi in ((1,20),(21,40),(21,200),(161,200)):
            g=d[(d.t>=lo-1)&(d.t<hi)].groupby(["condition","file"]).mean(numeric_only=True).groupby(level=0).mean()
            for re,v in [("equal_Re",g.mean()),*g.iterrows()]:
                rows.append(dict(role=role,seed=seed,mode=mode,tile=tile,cap=cap,lo=lo,hi=hi,condition=re,
                    amp_pp=100*v.amp/v.mse,phase_pp=100*v.phase/v.mse,extra_pp=100*(v.phase-v.amp)/v.mse,
                    phase_wave_pct=100*v.phase/v.wave,early_amp_pp=100*v.early_amp/v.late,early_phase_pp=100*v.early_phase/v.late))
    x=pd.DataFrame(rows);x.to_csv(R/f"{TAG}_oracle_summary.csv",index=False)
    print(x.query('role=="dev" and condition=="equal_Re" and lo==21 and hi==200 and tile==4 and cap==1').round(3).to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("task",choices=("collect","oracle","summary"));a=p.parse_args()
    if a.task=="summary":summary()
    else:
        native=Native() if a.task=="collect" else None
        if native is None:
            from reliability.backbone import configure
            configure()
        for role in ("fit","dev"):
            ds=Episodes("dipred",role) if native is not None else None
            for seed in (42,7):
                if a.task=="collect":collect(native,ds,role,seed)
                else:
                    df=oracle(data(role,seed),seed,role)
                    df.to_csv(R/f"{TAG}_oracle_{role}_{seed}.csv.gz",index=False)
