"""Fix the trajectory and late-parent target; vary the age of a physically measured observation prefix."""
import numpy as np
import pandas as pd
import torch
from .data import Episodes,ROOT,groups
from .full_residual_matched_age import predict_without_source_donors
from .full_residual_measured_driver import design
from .full_residual_native_tangent import linearized,wave
from .single_diffusion import SingleDiffusion
from .single_forecast import Forecast
from .stacked_transport import IssuedDraw
from wake_audit.evaluate import configure


GAPS=(0,5,10,30,70)


def moments(array):
    a=torch.as_tensor(array,device="cuda")
    recent=torch.arange(20,device="cuda")
    ahead=torch.arange(10,device="cuda")
    starts=list(range(0,a.size(1)-100+1,8))
    xx=xy=None
    for group in groups(starts,8):
        start=torch.tensor(group,device="cuda")[:,None]
        x=design(a[:,start+recent].transpose(0,1)).double().transpose(0,1).reshape(56,-1)
        y=torch.cat([wave(a[:,start+20+gap+ahead].transpose(0,1)).flatten(1,2)
                     for gap in GAPS],1).double().transpose(0,1).reshape(len(GAPS)*20,-1)
        v,u=x@x.T,x@y.T
        xx=v if xx is None else xx+v
        xy=u if xy is None else xy+u
    return torch.cat((xx,xy),1).cpu().numpy()/(len(starts)*32*64)


def predict(prefix,w):
    return (w@design(prefix)).reshape(len(prefix),2,10,32,64)


@torch.inference_mode()
def evaluate(model,draw,ds,role,held,regs,coefficients,source_weights):
    source_cases=ds.cases(200,"fit",42) if role=="held" else ds.cases(200,"dev")
    if role=="held":
        source_cases=[r for r in source_cases if r["re"] in held]
    rows=[]
    sampler=SingleDiffusion(draw.native)
    for batch in groups(source_cases,4 if role=="held" else 2):
        assert len({r["file"] for r in batch})==1
        fold=regs.index(batch[0]["re"])%5 if role=="held" else 5
        s=ds.load(batch,100)
        x=s[:,:,:20].contiguous()
        snapshots=[]
        def seen(t,h,p):
            snapshots.append((h,draw.field,p))
        if role=="held":
            predict_without_source_donors(model,x,5,batch,seen)
        else:
            model(x,100,observe=seen)
        issued=torch.cat([x]+[p for h,b,p in snapshots],2)
        for t in (20,80):
            h,b,p=snapshots[t//20]
            target_start=t+10
            actual=wave(s[:,:,target_start:target_start+10])
            previous_wave=wave(h[:,:,10:])
            e=(s[:,:,20+t:40+t]-p).double()
            local=torch.cat((wave(p).flatten(1,2),wave(b).flatten(1,2)),1).flatten(2).double()
            variants=[("oracle",-1,actual)]
            for gap in GAPS:
                stop=target_start-gap
                if stop<20:
                    continue
                for origin,z in (("measured_prefix",s),("issued_prefix",issued)):
                    variants.append((origin,gap,predict(z[:,:,stop-20:stop],coefficients[gap])))
            oracle_response={}
            for origin,gap,v in variants:
                d=torch.cat((torch.zeros_like(v),v-previous_wave),2)
                primal,j=linearized(sampler.draw,h,d)
                assert (primal-b).abs().max()<5e-6
                z=torch.cat((local,wave(j).flatten(1,2).flatten(2).double()),1)
                dims=(1,2,3,4)
                for seed in (42,7):
                    w=source_weights[seed,t,fold]
                    base=(w[:,:80]@local).reshape_as(e)
                    driven=(w[:,80:]@z[:,80:]).reshape_as(e)
                    if origin=="oracle":
                        oracle_response[seed]=driven
                    pred=base+driven
                    measures=torch.stack([e.square().mean(dims),(e.square()-(e-pred).square()).mean(dims),
                        actual.square().mean(dims),(actual-v).square().mean(dims),
                        ((actual-previous_wave)*(v-previous_wave)).mean(dims),(actual-previous_wave).square().mean(dims),
                        (v-previous_wave).square().mean(dims),(e.square()-(e-base).square()).mean(dims),
                        ((e-base)*driven).mean(dims),driven.square().mean(dims),(oracle_response[seed]*driven).mean(dims),
                        oracle_response[seed].square().mean(dims)],1)
                    for r,values in zip(batch,measures.cpu().tolist()):
                        rows.append(dict(role=role,seed=seed,t=t,file=r["file"],condition=r["re"],origin=r["start"],
                            prefix=origin,gap=gap,**dict(zip(("mse","gain","wave_power","wave_mse",
                            "dot","state_power","estimate_power","base_gain","child_dot","child_power","response_dot","oracle_power"),values))))
    return pd.DataFrame(rows)


if __name__=="__main__":
    configure("cuda")
    source=Episodes("dipred","fit")
    dev=Episodes("dipred","dev")
    regs=sorted({r["re"] for r in source.rows})
    held=regs[2::3]
    part={}
    for r in source.rows:
        if r["re"] not in held:
            part.setdefault(r["re"],[]).append(moments(source.arrays[r["file"]]))
    avg=np.mean([np.mean(v,axis=0) for v in part.values()],axis=0)
    xx,xy=avg[:,:56],avg[:,56:]
    ridge=.03*np.maximum(xx.diagonal(),xx.diagonal().mean()*.001)
    w=np.linalg.solve(xx+np.diag(ridge)+np.eye(len(xx))*1e-16,xy).T.reshape(len(GAPS),20,56).copy()
    np.savez_compressed(ROOT/"weights/full_residual_state_age.npz",gaps=GAPS,coefficients=w,held_Re=held)
    coefficients={g:torch.tensor(v,device="cuda",dtype=torch.float32) for g,v in zip(GAPS,w)}
    weights={}
    for seed in (42,7):
        with np.load(ROOT/"weights"/f"full_residual_tangent_context_{seed}.npz") as fitted:
            for t in (20,80):
                for fold in range(6):
                    weights[seed,t,fold]=torch.tensor(fitted[f"t{t}_fold{fold}_native"],device="cuda").double().T
    model=Forecast()
    draw=IssuedDraw(model.gain.path.native.native)
    model.gain.path.native=draw
    d=pd.concat([evaluate(model,draw,ds,role,held,regs,coefficients,weights) for ds,role in
                 ((source,"held"),(dev,"dev"))],ignore_index=True)
    p=ROOT/"results"
    calib_keys=["seed","t","prefix","gap"]
    z=d[d.role=="held"].groupby(calib_keys+["condition","file"])[["child_dot","child_power"]].mean()
    avg=z.groupby(calib_keys+["condition"]).mean().groupby(calib_keys).mean()
    scales=(avg.child_dot/avg.child_power.clip(lower=1e-20)).rename("source_scale")
    d=d.join(scales,on=calib_keys)
    d["scaled_gain"]=d.base_gain+2*d.source_scale*d.child_dot-d.source_scale**2*d.child_power
    d.to_csv(p/"full_residual_state_age_records.csv.gz",index=False)
    keys=["role","seed","t","prefix","gap"]
    cols=["mse","gain","wave_power","wave_mse","dot","state_power","estimate_power","base_gain","child_dot","child_power","response_dot","oracle_power","scaled_gain","source_scale"]
    re=d.groupby(keys+["condition","file"])[cols].mean().groupby(keys+["condition"]).mean()
    macro=re.groupby(keys).mean().assign(condition="equal_Re").set_index("condition",append=True)
    s=pd.concat((re,macro)).reset_index()
    s["gain_pct"]=100*s.gain/s.mse
    s["parent_wave_skill_pct"]=100*(1-s.wave_mse/s.wave_power)
    s["scaled_gain_pct"]=100*s.scaled_gain/s.mse
    s["response_cosine"]=s.response_dot/np.sqrt(s.child_power*s.oracle_power).clip(lower=1e-20)
    s["state_cosine"]=s["dot"]/np.sqrt(s.state_power*s.estimate_power).clip(lower=1e-20)
    s.to_csv(p/"full_residual_state_age_summary.csv",index=False)
    print(s.query('condition=="equal_Re" and prefix=="measured_prefix"').pivot_table(
        index=["role","seed","t"],columns="gap",values="gain_pct").round(3).to_string())
