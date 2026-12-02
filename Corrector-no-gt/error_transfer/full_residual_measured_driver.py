"""Can a short signed evolution law fitted to real velocities supply the native tangent's parent state?"""
import hashlib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .data import Episodes,ROOT,groups
from .full_residual_matched_age import predict_without_source_donors
from .full_residual_native_tangent import linearized,wave
from .single_diffusion import SingleDiffusion
from .single_forecast import Forecast
from .stacked_transport import IssuedDraw
from wake_audit.evaluate import configure


AGES=(1,2,4)
GAPS=((0,0),(0,-2),(0,2),(0,-4),(0,4),(-2,0),(2,0))


def design(prefix):
    n,c,t,h,w=prefix.shape
    blocks=wave(prefix).reshape(n,c,4,5,h,w).mean(3).flatten(1,2)
    pad=F.pad(blocks,(4,4,2,2),mode="replicate")
    return torch.cat([pad[:,:,2+dy:2+dy+h,4+dx:4+dx+w] for dy,dx in GAPS],1).flatten(2)


def fit_moments(array,lo,hi):
    a=torch.from_numpy(array[:,lo:hi]).cuda()
    starts=list(range(0,a.size(1)-100+1,8))
    xx=xy=None
    time=torch.arange(20,device="cuda")
    for chunk in groups(starts,8):
        ix=torch.tensor(chunk,device="cuda")[:,None]+time
        def sequence(shift):
            return a[:,ix+shift].transpose(0,1).contiguous()
        x=design(sequence(0)).double().transpose(0,1).reshape(56,-1)
        y=torch.cat([wave(sequence(20*age)).flatten(1,2) for age in AGES],1).double().transpose(0,1).reshape(120,-1)
        gram,cross=x@x.T,x@y.T
        xx=gram if xx is None else xx+gram
        xy=cross if xy is None else xy+cross
    return torch.cat((xx,xy),1).cpu().numpy()/(len(starts)*32*64)


def solve(moment):
    xx,xy=moment[:,:56],moment[:,56:]
    ridge=.03*np.maximum(xx.diagonal(),xx.diagonal().mean()*.001)
    return np.linalg.solve(xx+np.diag(ridge)+np.eye(56)*1e-16,xy).reshape(56,3,40).transpose(1,2,0).copy()


def predict(x,weights,index):
    return (weights[index]@design(x)).reshape(len(x),2,20,32,64)


def cases(ds,role,seed):
    if role=="dev":
        return ds.cases(200,role)
    out=[]
    for r in ds.rows:
        rng=np.random.default_rng(seed+int.from_bytes(hashlib.sha256(r["file"].encode()).digest()[:4],"little"))
        half=r["frames"]//2
        for i,(lo,hi) in enumerate(((0,half),(half,r["frames"]))):
            edges=np.linspace(lo,hi-120+1,3,dtype=int)
            for left,right in zip(edges[:-1],edges[1:]):
                out.append(dict(r,half=i,start=int(rng.integers(left,right))))
    return out


@torch.inference_mode()
def collect(model,draw,ds,role,seed,global_filter,file_filters,held):
    sampler=SingleDiffusion(draw.native)
    rows=[]
    for batch in groups(cases(ds,role,seed),2):
        assert len({r["file"] for r in batch})==1
        s=ds.load(batch,100)
        x=s[:,:,:20].contiguous()
        snap=[]
        last=x
        def visit(t,h,p):
            nonlocal last
            assert torch.equal(h,last)
            last=p
            snap.append((h,draw.field,p))
        labels=[]
        def count(_,args):
            labels.append(int(args[1][0]))
        hook=draw.native.net.net.register_forward_pre_hook(count)
        try:
            if role=="fit":
                predict_without_source_donors(model,x,5,batch,visit)
            else:
                model(x,100,observe=visit)
            assert labels==[99,66,33,0]*5
            labels.clear()
            expected=0
            for i,age in enumerate(AGES):
                h,b,p=snap[age]
                old_h=snap[age-1][0]
                y=s[:,:,20*age:20*(age+1)]
                error=s[:,:,20*(age+1):20*(age+2)]-p
                actual=wave(y)
                global_x=predict(x,global_filter,i)
                global_h=global_x if age==1 else predict(old_h,global_filter,0)
                candidates={"zero":torch.zeros_like(h),"global_initial":global_x,"global_recent":global_h,
                            "measured":actual}
                if role=="fit":
                    r=batch[0]
                    assert len({v["half"] for v in batch})==1
                    w=file_filters[r["file"],1-r["half"]]
                    local_x=predict(x,w,i)
                    candidates.update(file_initial=local_x,file_recent=local_x if age==1 else predict(old_h,w,0))
                responses={}
                for arm,q in candidates.items():
                    d=q-wave(h)
                    # For the second window both prefix choices refer to the exact same observation.
                    key = arm.replace("recent","initial") if age==1 else arm
                    if key not in responses:
                        primal,value=linearized(sampler.draw,h,d)
                        assert (primal-b).abs().max()<5e-6
                        responses[key]=wave(value)
                        expected+=1
                    j=responses[key]
                    dsq=(1,2,3,4)
                    vals=torch.stack([error.square().mean(dsq),(error*j).mean(dsq),j.square().mean(dsq),
                                      (error*j.flip(2)).mean(dsq),(error*d).mean(dsq),d.square().mean(dsq),
                                      (d*(actual-wave(h))).mean(dsq),(actual-wave(h)).square().mean(dsq),
                                      q.square().mean(dsq),(q*actual).mean(dsq),actual.square().mean(dsq)],1)
                    for row,v in zip(batch,vals.cpu().tolist()):
                        rows.append(dict(role="dev" if role=="dev" else "held" if row["re"] in held else "train",
                            seed=seed,file=row["file"],condition=row["re"],origin=row["start"],window=age+1,arm=arm,
                            **dict(zip(("mse","dot","power","rev_dot","copy_dot","copy_power","parent_dot","parent_truth",
                                        "estimate_power","estimate_dot","actual_wave"),v))))
            assert labels==[99,66,33,0]*expected
        finally:
            hook.remove()
    return pd.DataFrame(rows)


def summarize(d):
    keys=["seed","window","arm"]
    cols=["dot","power","copy_dot","copy_power"]
    a=d[d.role=="train"].groupby(keys+["condition","file"])[cols].mean().groupby(keys+["condition"]).mean().groupby(keys).mean()
    d=d.join((a["dot"]/a.power.clip(lower=1e-18)).rename("scale"),on=keys)
    d=d.join((a.copy_dot/a.copy_power.clip(lower=1e-18)).rename("copy_scale"),on=keys)
    d["gain"]=2*d.scale*d["dot"]-d.scale**2*d.power
    d["copy_gain"]=2*d.copy_scale*d.copy_dot-d.copy_scale**2*d.copy_power
    d["reverse_gain"]=2*d.scale*d.rev_dot-d.scale**2*d.power
    d["wave_gain"]=2*d.estimate_dot-d.estimate_power
    keys=["role"]+keys
    cols=["mse","gain","copy_gain","reverse_gain","wave_gain","actual_wave","scale","copy_scale","parent_dot","parent_truth","copy_power"]
    re=d.groupby(keys+["condition","file"])[cols].mean().groupby(keys+["condition"]).mean()
    macro=re.groupby(keys).mean().assign(condition="equal_Re").set_index("condition",append=True)
    s=pd.concat((re,macro)).reset_index()
    s["gain_pct"]=100*s.gain/s.mse
    s["copy_gain_pct"]=100*s.copy_gain/s.mse
    s["reverse_gain_pct"]=100*s.reverse_gain/s.mse
    s["physical_wave_skill_pct"]=100*s.wave_gain/s.actual_wave
    s["parent_cosine"]=s.parent_dot/np.sqrt(s.parent_truth*s.copy_power).clip(lower=1e-20)
    return d,s


if __name__=="__main__":
    configure("cuda")
    source=Episodes("dipred","fit")
    dev=Episodes("dipred","dev")
    held=sorted({r["re"] for r in source.rows})[2::3]
    moments,by_re={},{}
    for row in source.rows:
        name=row["file"]
        n=source.arrays[name].shape[1]
        for i,(lo,hi) in enumerate(((0,n//2),(n//2,n))):
            moments[name,i]=fit_moments(source.arrays[name],lo,hi)
        if row["re"] not in held:
            by_re.setdefault(row["re"],[]).append((moments[name,0]+moments[name,1])/2)
    global_filter=solve(np.mean([np.mean(v,axis=0) for v in by_re.values()],axis=0))
    local={k:solve(v) for k,v in moments.items()}
    np.savez_compressed(ROOT/"weights/full_residual_measured_driver.npz",global_filter=global_filter,
        **{name+"_"+str(i):v for (name,i),v in local.items()})
    global_filter=torch.tensor(global_filter,dtype=torch.float32,device="cuda")
    local={k:torch.tensor(v,dtype=torch.float32,device="cuda") for k,v in local.items()}
    model=Forecast()
    draw=IssuedDraw(model.gain.path.native.native)
    model.gain.path.native=draw
    dev_table=collect(model,draw,dev,"dev",42,global_filter,local,held)
    rows=[]
    for seed in (42,7):
        rows.extend((collect(model,draw,source,"fit",seed,global_filter,local,held),dev_table.assign(seed=seed)))
        print("collected",seed,flush=True)
    d,s=summarize(pd.concat(rows,ignore_index=True))
    d.to_csv(ROOT/"results/full_residual_measured_driver_records.csv.gz",index=False)
    s.to_csv(ROOT/"results/full_residual_measured_driver_summary.csv",index=False)
    print(s.query('condition=="equal_Re" and window==2').pivot_table(index=["role","seed"],columns="arm",
          values="gain_pct").round(3).to_string())
