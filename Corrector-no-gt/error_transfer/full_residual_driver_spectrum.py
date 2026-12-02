"""Test whether short observed prefixes identify persistent oscillations of the signed local wake increment."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data import Episodes, ROOT
from .full_residual_local_drivers import DEN, TAG as DRIVERS, Target
from .full_residual_motion_state import Dense
from .full_residual_smoother import Bank
from .full_residual_train import atomic_save
from wake_audit.evaluate import configure


TAG = "full_residual_driver_spectrum"
LENGTH = 128
HARMONICS = 3
GAPS = (0,5,10,20,40,80,120,160,180)


def spatial(grid, v):
    return grid.local(v).permute(0,3,1,2,4).flatten(2)


class Record:
    def __init__(self,ds,grid,i):
        v=ds.v[i,:ds.length[i]].transpose(0,1)
        self.z=spatial(grid,v[None])[0]
        self.speed=v.square().sum(0).mean((1,2)).sqrt().double()
        self.file=ds.rows[i]["file"]
        self.condition=ds.rows[i]["re"]


def spectrum(z,speed,base_speed,scaled):
    # Interpolate a measured *reference portion* to a common advective sampling interval.
    factor=float(speed.mean()/base_speed) if scaled else 1.
    tt=torch.arange(0,len(z)-1,1/factor,device=z.device,dtype=torch.float64)
    ii=tt.long()
    series=z[ii]+(tt-ii)[:,None]*(z[ii+1]-z[ii])
    if len(series)<LENGTH:
        raise ValueError("reference interval too short for chosen transform")
    blocks=series.unfold(0,LENGTH,24).transpose(1,2)
    taper=torch.hann_window(LENGTH,periodic=False,device=z.device,dtype=z.dtype)
    centered=blocks-(blocks*taper[None,:,None]).sum(1,keepdim=True)/taper.sum()
    return torch.fft.rfft(centered*taper[None,:,None],dim=1)/taper.square().sum().sqrt()


def fit_modes(records,readout,scaled=False):
    base_speed=float(np.mean([float(speed.mean()) for _,speed,_ in records]))
    spectra=[]
    for z,speed,wt in records:
        s=spectrum(z,speed,base_speed,scaled)
        # Give each recording the prescribed weight after removing its overall fluctuation scale.
        unit=(z-z.mean(0)).square().mean().clamp_min(1e-8).sqrt()
        spectra.append(s*np.sqrt(wt/len(s))/unit)
    s=torch.cat(spectra)
    f=torch.arange(s.size(1),device=s.device,dtype=torch.float64)/LENGTH
    response=(s[:,:,48:]@readout.to(s.dtype))*(torch.exp(-2j*torch.pi*f)-1)[None,:,None]/2**.5
    power=response.abs().square().sum((0,2))
    valid=(f>=2/LENGTH)&(f<=.4)
    remaining=power.clone()
    remaining[~valid]=-1.
    peaks=[]
    fields=[]
    for _ in range(HARMONICS):
        peak=int(remaining.argmax())
        ids=torch.arange(peak-1,peak+2,device=s.device)
        frequency=(f[ids]*power[ids]).sum()/power[ids].sum()
        peaks.append(float(frequency))
        y=response[:,ids].flatten(0,1)
        x=s[:,ids].flatten(0,1)
        eig,v=torch.linalg.eigh(y.mH@y)
        a=y@v[:,-1]
        # Regress each complex spatial coefficient on the same signed phase.
        phi=(a.conj()[:,None]*x).sum(0)/a.abs().square().sum().clamp_min(1e-20)
        fields.append(phi/phi.abs().square().mean().clamp_min(1e-15).sqrt())
        remaining[(f-f[peak]).abs()<=2.5/LENGTH]=-1.
    bands=torch.zeros_like(valid)
    for freq in peaks:
        bands|=(f-freq).abs()<=1.5/LENGTH
    return dict(frequency=torch.tensor(peaks,device=s.device,dtype=torch.float64),shape=torch.stack(fields),
                base_speed=base_speed,scaled=scaled,band_fraction=float(power[valid&bands].sum()/power[valid].sum()))


def extrapolate(prefix,speed,model,readout,gaps,phase="forward"):
    # Complex phases are fitted only to the 20 observations in this prefix.
    n=len(prefix)
    factor=speed/model["base_speed"] if model["scaled"] else torch.ones_like(speed)
    omega=2*torch.pi*model["frequency"][None]*factor[:,None]
    if phase=="opposite":
        omega=-omega
    clock=torch.arange(-19,1,device=prefix.device,dtype=torch.float64)
    temporal=torch.exp(1j*omega[:,None,:]*clock[None,:,None])
    modes=temporal[:,:,:,None]*model["shape"][None,None]
    modes=modes-modes.mean(1,keepdim=True)
    design=torch.stack((modes.real,-modes.imag),-1).permute(0,1,3,2,4).flatten(1,2).flatten(2)
    signal=prefix-prefix.mean(1,keepdim=True)
    if phase=="shuffled":
        perm=torch.tensor([4,15,8,1,18,11,5,0,14,9,3,17,6,13,2,19,10,7,16,12],device=prefix.device)
        signal=signal[:,perm]
    xx=design.mT@design
    d=xx.diagonal(dim1=1,dim2=2)
    coeff=torch.linalg.solve(xx+torch.diag_embed(.08*d+.001*d.mean(1,keepdim=True)),design.mT@signal.flatten(1)[:,:,None])
    c=coeff[:,:,0].reshape(n,HARMONICS,2)
    amplitude=torch.complex(c[:,:,0],c[:,:,1])
    # Target is the actual change from frame 9 to 10 in the first ten future frames.
    dt=torch.as_tensor(gaps,device=omega.device,dtype=omega.dtype)+10
    rot=torch.exp(1j*omega[:,None]*dt[None,:,None])
    diff=(torch.exp(-1j*omega)-1)/2**.5
    target=model["shape"][:,48:]@readout.to(model["shape"].dtype)
    return ((rot*(amplitude*diff)[:,None])@target).real


def reference_parts(record):
    middle=len(record.z)//2
    return ((0,middle,middle,len(record.z)),(middle,len(record.z),0,middle))


def split_models(ds,records,readout):
    source_re=[records[i].condition for i in ds.train]
    tr=[(records[i].z,records[i].speed,1/source_re.count(records[i].condition)) for i in ds.train]
    shared={key:fit_modes(tr,readout,scaled=(key=="scaled_source")) for key in ("source","scaled_source")}
    local={}
    for i in np.flatnonzero(ds.held):
        rec=records[i]
        for half,(lo,hi,ref0,ref1) in enumerate(reference_parts(rec)):
            local[i,half]=fit_modes([(rec.z[ref0:ref1],rec.speed[ref0:ref1],1.)],readout)
    return shared,local


def physical(ds,records,readout,shared,local):
    rows=[]
    for i in np.flatnonzero(ds.held):
        rec=records[i]
        for half,(lo,hi,_,_) in enumerate(reference_parts(rec)):
            starts=torch.tensor(np.linspace(lo,hi-210,18).astype(int),device="cuda")
            assert len(starts.unique())==len(starts) and int(starts.min())>=lo and int(starts.max())+210<=hi
            x=rec.z[starts[:,None]+torch.arange(20,device="cuda")]
            speed=rec.speed[starts[:,None]+torch.arange(20,device="cuda")].mean(1)
            t=starts[:,None]+29+torch.tensor(GAPS,device="cuda")[None]
            target=(rec.z[t-1,48:]-rec.z[t,48:])@readout/2**.5
            for arm,model in dict(shared,held_other_half=local[i,half]).items():
                for phase in ("forward","opposite","shuffled"):
                    est=extrapolate(x,speed,model,readout,GAPS,phase)
                    powers=[v.square().sum(-1) for v in (target,est,target-est)]
                    dot=(target*est).sum(-1)
                    for a,start in enumerate(starts.tolist()):
                        for k,gap in enumerate(GAPS):
                            rows.append(dict(file=rec.file,condition=rec.condition,origin=start,half=half,gap=gap,
                                             arm=arm,phase=phase,reference=float(powers[0][a,k]),power=float(powers[1][a,k]),
                                             mse=float(powers[2][a,k]),dot=float(dot[a,k]),band_fraction=model["band_fraction"]))
    return pd.DataFrame(rows)


def closed_screen(bank,grid,ds,records,shared,local,weights,readout,seed):
    lookup={s.file:i for i,s in enumerate(records)}
    rows=[]
    for role,table in (("cal",bank.new),("held",bank.held[bank.held.origin_seed==seed])):
        for _,part in table.groupby("file"):
            idx=torch.tensor(part.index.values,device="cuda")
            x=bank.issued[idx,0]
            root=spatial(grid,x)
            speed=x.double().square().sum(1).mean((1,2,3)).sqrt()
            rec=records[lookup[part.file.iloc[0]]]
            for j in range(1,10):
                h,p,b,y=bank.issued[idx,j],bank.issued[idx,j+1],bank.raw[idx,j+1],bank.truth[idx,j+1]
                base=(grid.design(h,p,b)@weights[False,"base"]).double()
                target=grid.project(y[:,:,10:]-p[:,:,10:]).double()-base
                early=spatial(grid,p[:,:,:10])
                issued=(early[:,-2,48:]-early[:,-1,48:])@readout/2**.5
                for arm,m in shared.items():
                    for context,prefix,gs in (("initial",root,20*j),("published",spatial(grid,h),0)):
                        q=extrapolate(prefix,speed,m,readout,[gs])[:,0]
                        for phase,est in (("forward",q),("other_origin",q.roll(2,0))):
                            # Remove known -issued separately to isolate phase information.
                            z=torch.stack((-issued,est,target),1)
                            gram=(z@z.mT/DEN).cpu().numpy()
                            for row,g,err in zip(part.itertuples(),gram,bank.mse[idx,j].tolist()):
                                r=dict(role=role,file=row.file,condition=row.condition,origin=row.origin,window=j+1,
                                       arm=arm,phase=phase,context=context,mse=err)
                                r.update({f"g{a}{b}":g[a,b] for a in range(3) for b in range(a,3)})
                                rows.append(r)
    return pd.DataFrame(rows)


def summary(d,keys,values):
    re=d.groupby(keys+["condition","file"])[values].mean().groupby(keys+["condition"]).mean()
    eq=re.groupby(keys).mean().assign(condition="equal_Re").set_index("condition",append=True)
    return pd.concat((re,eq)).reset_index()


def scores(d):
    from .full_residual_smoother_scores import calibrated
    keys=["arm","phase","context"]
    out=[];weights={}
    for k,part in d.groupby(keys+[d.window.clip(upper=4)]):
        g=np.empty((len(part),3,3))
        for i in range(3):
            for j in range(i,3):
                g[:,i,j]=g[:,j,i]=part[f"g{i}{j}"]
        cal=part[part.role=="cal"]
        wt=1/(cal.groupby("condition").file.transform("nunique")*cal.groupby("file").file.transform("size"))
        base,full=calibrated(np.average(g[part.role=="cal"],axis=0,weights=wt))
        def gain(w):
            return 2*g[:,:-1,-1]@w-np.einsum("i,nij,j->n",w,g[:,:-1,:-1],w)
        weights[k]=(base,full)
        out.append(part.assign(increment=gain(full)-gain(base)))
    raw=pd.concat(out,ignore_index=True)
    panels=[]
    for name,q in (("21-200",raw),("W2",raw[raw.window==2]),("W5",raw[raw.window==5]),("161-200",raw[raw.window>=9])):
        s=summary(q,keys+["role"],["mse","increment"])
        panels.append(s.assign(period=name,increment_pct=100*s.increment/s.mse))
    return raw,pd.concat(panels,ignore_index=True),weights


def synthetic(readout):
    torch.manual_seed(91)
    shape=torch.randn(1,144,device="cuda",dtype=torch.complex128)
    freq=.078125
    t=torch.arange(80,device="cuda",dtype=torch.float64)
    field=(torch.exp(2j*torch.pi*freq*t[:,None])*shape).real
    model=dict(shape=torch.cat([shape,shape*0,shape*0]),frequency=t.new_tensor([freq,.12,.19]),scaled=False)
    pred=extrapolate(field[None,:20],t.new_ones(1),model,readout,[0,5,20])
    ids=torch.tensor([29,34,49],device="cuda")
    y=(field[ids-1,48:]-field[ids,48:])@readout/2**.5
    assert float(((pred[0]-y).norm()/y.norm()))<.09 and float((pred[0]*y).sum())>0


@torch.inference_mode()
def main(seeds):
    grid=Target();ds=Dense(Episodes("dipred","fit"));bank=Bank()
    records=[Record(ds,grid,i) for i in range(len(ds.rows))]
    for seed in seeds:
        w=torch.load(ROOT/"weights"/f"{DRIVERS}_s{seed}.pt",map_location="cuda")["readouts"]
        readout=w[False,"last_two",("middle","down"),"signed"].double()
        synthetic(readout)
        shared,local=split_models(ds,records,readout)
        d=physical(ds,records,readout,shared,local)
        tag=f"{TAG}_s{seed}"; dest=ROOT/"results"
        d.to_csv(dest/(tag+"_physical.csv.gz"),index=False)
        s=summary(d,["gap","arm","phase"],["reference","power","mse","dot","band_fraction"])
        s=s.assign(direct_skill_pct=100*(1-s.mse/s.reference),cosine=s["dot"]/(s.power*s.reference).clip(lower=1e-30).pow(.5))
        s.to_csv(dest/(tag+"_physical_summary.csv"),index=False)
        raw,out,coef=scores(closed_screen(bank,grid,ds,records,shared,local,w,readout,seed))
        raw.to_csv(dest/(tag+"_records.csv.gz"),index=False);out.to_csv(dest/(tag+"_summary.csv"),index=False)
        def pack(m):
            return {k:(v.cpu() if torch.is_tensor(v) else v) for k,v in m.items()}
        atomic_save(dict(shared={k:pack(v) for k,v in shared.items()},local={(records[i].file,h):pack(v) for (i,h),v in local.items()},
                         calibration=coef),ROOT/"weights"/(tag+".pt"))
        print(seed,s.query('condition=="equal_Re" and phase=="forward"').pivot(index="gap",columns="arm",values="cosine").round(3).to_string(),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seeds",nargs="+",type=int,default=[42,7])
    args=p.parse_args()
    configure("cuda")
    main(args.seeds)
