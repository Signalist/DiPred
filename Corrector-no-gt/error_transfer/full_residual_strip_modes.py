"""Source-only phase test using coherent spatial modes learned from the opposite half of the same flow record."""
import json
import numpy as np
import pandas as pd
import torch

from .data import Episodes,ROOT
from .full_residual_matched_age import predict_without_source_donors
from .full_residual_native_tangent import wave,linearized
from .full_residual_spatial_response import load_readouts
from .full_residual_strip_history import StripGrid,Bank,split
from .single_diffusion import SingleDiffusion
from .single_forecast import Forecast
from .stacked_transport import IssuedDraw
from wake_audit.evaluate import configure


def spectral_modes(record):
    # A single complex spatial mode at each selected, separated spectral peak. No evaluation-interval phase is fitted here.
    segment=96
    shifts=torch.arange(0,len(record)-segment+1,12,device=record.device)
    values=record.flatten(1)[shifts[:,None]+torch.arange(segment,device=record.device)]
    values=values-values.mean(1,keepdim=True)
    spectra=torch.fft.rfft(values*torch.hann_window(segment,device=record.device,dtype=values.dtype)[None,:,None],n=256,dim=1)
    spectra=spectra.transpose(0,1)
    gram=spectra@spectra.mH
    e,v=torch.linalg.eigh(gram)
    frequencies=torch.arange(len(spectra),device=record.device,dtype=record.dtype)/256
    # Weight frequency power by the fraction expressed as a fluctuation within ten frames.
    width=(1-torch.sinc(10*frequencies).square()/torch.sinc(frequencies).square()).clamp_min(0)
    strength=e[:,-1]*width
    strength[(frequencies<1/96)|(frequencies>.35)]=-1.
    locations=[]
    for _ in range(4):
        idx=int(strength.argmax())
        locations.append(idx)
        strength[(frequencies-frequencies[idx]).abs()<1/48]=-1.
    ix=torch.tensor(locations,device=record.device)
    spatial=(v[ix,:,-1:].mH@spectra[ix]).squeeze(1)/e[ix,-1:].sqrt().clamp_min(1e-12)
    return frequencies[ix],spatial


class Modes:
    def __init__(self,record):
        self.freq,self.spatial=spectral_modes(record)
        self.n_features=record.shape[-1]

    def design(self,ticks):
        phase=2*torch.pi*ticks[:,None]*self.freq[None]
        spatial=torch.exp(1j*phase)[:,:,None]*self.spatial[None]
        return torch.stack((spatial.real,spatial.imag),2).flatten(1,2)

    def fit(self,ticks,z,views):
        x=self.design(ticks).reshape(len(ticks),8,3,self.n_features)[:,:,views].flatten(2)
        x=x-x.mean(0,keepdim=True)
        x=x.transpose(0,1).flatten(1)
        obs=z[:,:,views].flatten(2)
        obs=(obs-obs.mean(1,keepdim=True)).flatten(1)
        gram=x@x.T
        ridge=.025*torch.maximum(gram.diag(),gram.diag().mean()*.02)+1e-12
        return torch.linalg.solve(gram+ridge.diag(),x@obs.T).T

    def decode(self,ticks,weights):
        d=self.design(ticks)
        z=torch.einsum("bf,tfd->btd",weights,d-d.mean(0,keepdim=True))
        return z.unflatten(-1,(3,self.n_features))


def summarize(d):
    keys=["gap","arm"]
    vals=["power","pred","dot","mse","state_power","state_pred","state_dot","child_mse","child_gain"]
    re=d.groupby(keys+["condition","file"])[vals].mean().groupby(keys+["condition"]).mean()
    eq=re.groupby(keys).mean().assign(condition="equal_Re").set_index("condition",append=True)
    s=pd.concat((re,eq)).reset_index()
    s["skill_pct"]=100*(1-s.mse/s.power)
    s["state_cosine"]=s.state_dot/np.sqrt(s.state_power*s.state_pred).clip(lower=1e-20)
    s["child_gain_pct"]=100*s.child_gain/s.child_mse
    return s


@torch.inference_mode()
def main():
    data=Episodes("dipred","fit")
    grid=StripGrid().cuda()
    bank=Bank(data,grid)
    _,held=split(bank)
    regimes=sorted({r["re"] for r in data.rows})
    model=Forecast()
    draw=IssuedDraw(model.gain.path.native.native)
    model.gain.path.native=draw
    sampler=SingleDiffusion(draw.native)
    readouts=load_readouts()
    rows,modes_out=[],[]
    for i in held:
        info=data.rows[i]
        n=bank.lengths[i]
        mid=n//2
        for half,(lo,hi,train_lo,train_hi) in enumerate(((0,mid,mid,n),(mid,n,0,mid))):
            assert hi<=train_lo or lo>=train_hi
            modes=Modes(bank.values[i,train_lo:train_hi].double())
            for frequency in modes.freq.tolist():
                modes_out.append(dict(file=info["file"],condition=info["re"],evaluated_half=half,training_begin=train_lo,
                                      training_end=train_hi,cycles_per_frame=frequency))
            origins=np.linspace(lo+80,hi-120,4).astype(int)
            assert np.all(origins-80>=lo) and np.all(origins+120<=hi)
            batch=[dict(info,start=int(start)) for start in origins]
            seq=data.load(batch,100)
            x=seq[:,:,:20].contiguous()
            snapshots=[]
            def capture(t,h,p):
                assert torch.equal(h,snapshots[-1][2] if snapshots else x)
                snapshots.append((h,draw.field,p))
            predict_without_source_donors(model,x,5,batch,capture)
            starts=torch.tensor(origins,device="cuda")
            history=bank.values[i,starts[:,None]+torch.arange(-80,20,device="cuda")].double()
            fits={}
            for name,length,views in (("joint20",20,[0,1,2]),("joint100",100,[0,1,2]),("interior20",20,[1]),
                                       ("down20",20,[2])):
                fits[name]=modes.fit(torch.arange(1-length,1,device="cuda"),history[:,-length:],views)
            for gap in (10,70):
                j=(gap+10)//20
                h,b,p=snapshots[j]
                ticks=torch.arange(gap+1,gap+11,device="cuda")
                target=bank.values[i,starts[:,None]+19+ticks].double()
                actual=target-target.mean(1,keepdim=True)
                oracle=modes.fit(ticks,target,[0,1,2])
                a=fits["joint20"].unflatten(1,(4,2))
                o=oracle.unflatten(1,(4,2))
                def amplitude(v):
                    return v.norm(dim=-1,keepdim=True).clamp_min(1e-12)
                arms=dict(fits,other_start=fits["joint20"].roll(1,0),future_amplitude=(a/amplitude(a)*amplitude(o)).flatten(1),
                          future_phase=(o/amplitude(o)*amplitude(a)).flatten(1),future_both=oracle)
                parent_coeff=grid.encode(wave(h[:,:,10:])).double()
                true_error=actual-parent_coeff
                child=(seq[:,:,20*(j+1):20*(j+2)]-p).double()
                context=torch.cat((wave(p).flatten(1,2),wave(b).flatten(1,2)),1).flatten(2).double()
                fold=regimes.index(info["re"])%5
                for arm,coeff in arms.items():
                    pred=modes.decode(ticks,coeff)
                    signed=pred-parent_coeff
                    part=grid.decode(signed.float())
                    primal,derivative=linearized(sampler.draw,h,torch.cat((torch.zeros_like(part),part),2))
                    torch.testing.assert_close(primal,b,atol=5e-6,rtol=0)
                    z=torch.cat((context,wave(derivative).flatten(1,2).flatten(2).double()),1)
                    for seed in (42,7):
                        output=(readouts[seed,20*j,fold]@z).reshape_as(child)
                        dims=(1,2,3)
                        vals=torch.stack((actual.square().mean(dims),pred.square().mean(dims),(actual*pred).mean(dims),
                                          (actual-pred).square().mean(dims),true_error.square().mean(dims),
                                          signed.square().mean(dims),(true_error*signed).mean(dims),
                                          child.square().mean((1,2,3,4)),(child.square()-(child-output).square()).mean((1,2,3,4))),1)
                        for origin,values in zip(origins,vals.tolist()):
                            rows.append(dict(file=info["file"],condition=info["re"],half=half,origin=origin,seed=seed,
                                             gap=gap,arm=arm,**dict(zip(("power","pred","dot","mse","state_power","state_pred",
                                                "state_dot","child_mse","child_gain"),values))))
    root=ROOT/"results"
    d=pd.DataFrame(rows)
    d.to_csv(root/"full_residual_strip_modes_records.csv.gz",index=False)
    s=pd.concat([summarize(group).assign(seed=seed) for seed,group in d.groupby("seed")],ignore_index=True)
    s.to_csv(root/"full_residual_strip_modes_summary.csv",index=False)
    pd.DataFrame(modes_out).to_csv(root/"full_residual_strip_modes_frequencies.csv",index=False)
    print(s.query('condition=="equal_Re" and seed==42')[["gap","arm","skill_pct","state_cosine","child_gain_pct"]].round(3).to_string(index=False))


if __name__=="__main__":
    configure("cuda")
    main()
