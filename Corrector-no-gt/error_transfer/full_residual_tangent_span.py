"""Localize the offline propagation effect to disjoint contrasts within the previous 20 frames."""
import numpy as np
import pandas as pd
import torch
from .data import Episodes,ROOT,groups
from .full_residual_measured_driver import predict
from .full_residual_native_tangent import linearized,wave
from .single_diffusion import SingleDiffusion
from .single_forecast import Forecast
from .stacked_transport import IssuedDraw
from wake_audit.evaluate import configure


def late_parts(v):
    tail=v[:,:,10:]
    time=torch.arange(10,device=v.device,dtype=v.dtype).view(1,1,10,1,1)-4.5
    ramp=time*(tail*time).sum(2,keepdim=True)/time.square().sum()
    five=tail.unflatten(2,(2,5)).mean(3).repeat_interleave(5,2)
    terminal_time=torch.full_like(time,-1/9)
    terminal_time[:,:,-1:]=1
    terminal=terminal_time*(tail*terminal_time).sum(2,keepdim=True)/terminal_time.square().sum()
    last=torch.cat((torch.zeros_like(tail[:,:,:5]),wave(tail[:,:,5:])),2)
    zero=torch.zeros_like(tail)
    return {k:torch.cat((zero,z),2) for k,z in
            (("trend",ramp),("step",wave(five)),("last_five",last),("terminal",terminal))}


def components(v):
    left,right=v.chunk(2,2)
    zero=torch.zeros_like(left)
    a=torch.cat((wave(left),zero),2)
    b=torch.cat((zero,wave(right)),2)
    c=wave(v)-a-b
    return a,b,c


@torch.inference_mode()
def measure():
    ds=Episodes("dipred","dev")
    model=Forecast()
    draw=IssuedDraw(model.gain.path.native.native)
    model.gain.path.native=draw
    sampler=SingleDiffusion(draw.native)
    with np.load(ROOT/"weights/full_residual_measured_driver.npz") as f:
        fir=torch.tensor(f["global_filter"],device="cuda",dtype=torch.float32)
    ws={}
    for seed in (42,7):
        with np.load(ROOT/"weights"/f"full_residual_tangent_context_{seed}.npz") as f:
            for t in (20,80):
                ws[seed,t]=torch.tensor(f[f"t{t}_fold5_native"],device="cuda").double().T
    rows=[]
    for batch in groups(ds.cases(200,"dev"),2):
        s=ds.load(batch,100)
        snapshots=[]
        def issued(t,h,p):
            snapshots.append((h,draw.field,p))
        model(s[:,:,:20].contiguous(),100,observe=issued)
        for t in (20,80):
            h,b,p=snapshots[t//20]
            old_h=snapshots[t//20-1][0]
            past=s[:,:,t:t+20]-h
            e=(s[:,:,20+t:40+t]-p).double()
            a,l,c=components(past)
            proxy=predict(old_h,fir,0)-wave(h)
            early_law,late_law,coarse_law=components(proxy)
            def action(z):
                primal,j=linearized(sampler.draw,h,z)
                assert float((primal-b).abs().max())<5e-6
                return wave(j).double()
            early,late,coarse=(action(z) for z in (a,l,c))
            full=action(wave(past))
            torch.testing.assert_close(early+late+coarse,full,rtol=.0002,atol=2e-6)
            alternatives=dict(empty=torch.zeros_like(full),full=full,early=early,late=late,coarse=coarse,
                              without_early=full-early,without_late=full-late,without_coarse=full-coarse,
                              estimated_early=action(early_law),estimated_late=action(late_law),
                              estimated_coarse=action(coarse_law))
            for name,part in late_parts(past).items():
                contribution=action(part)
                alternatives[name]=contribution
                alternatives["late_without_"+name]=late-contribution
            for name,part in late_parts(proxy).items():
                alternatives["estimated_"+name]=action(part)
            local=torch.cat([wave(v).flatten(1,2) for v in (p,b)],1).flatten(2).double()
            for seed in (42,7):
                w=ws[seed,t]
                base=w[:,:80]@local
                for arm,j in alternatives.items():
                    pred=(base+w[:,80:]@j.flatten(1,2).flatten(2)).reshape_as(e)
                    gain=(e.square()-(e-pred).square()).mean((1,2,3,4))
                    for r,m,v in zip(batch,e.square().mean((1,2,3,4)).tolist(),gain.tolist()):
                        rows.append(dict(seed=seed,t=t,arm=arm,file=r["file"],origin=r["start"],condition=r["re"],
                                         mse=m,gain=v))
    return pd.DataFrame(rows)


if __name__=="__main__":
    configure("cuda")
    p=ROOT/"results"
    d=measure()
    d.to_csv(p/"full_residual_tangent_span_records.csv.gz",index=False)
    keys=["seed","t","arm"]
    re=d.groupby(keys+["condition","file"])[["mse","gain"]].mean().groupby(keys+["condition"]).mean()
    macro=re.groupby(keys).mean().assign(condition="equal_Re").set_index("condition",append=True)
    s=pd.concat((re,macro)).reset_index()
    s["gain_pct"]=100*s.gain/s.mse
    s.to_csv(p/"full_residual_tangent_span_summary.csv",index=False)
    print(s.query('condition=="equal_Re"').pivot_table(index=["seed","t"],columns="arm",values="gain_pct").round(3))
