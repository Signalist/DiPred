"""Infer the moving part of the initial observations under the causal flow rotation and transport its error."""
from time import perf_counter
import json
import numpy as np
import pandas as pd
import torch
from .data import Episodes, ROOT, groups
from .full_residual_learned_release import summarize as rollout_summary
from .full_residual_matched_age import predict_without_source_donors
from .full_residual_momentum import centered,summary
from .full_residual_weak_propagation import FlowRotation
from .metrics import record
from .single_forecast import Forecast
from .stacked_transport import IssuedDraw
from wake_audit.evaluate import configure


STATES=("observed","reverse_prefix","reset")
ARMS=("current","direct","parent","joint")


def invert(a, step, ridge=.04):
    # a[t] = bias + state_at_last @ step**(T-1-t), with a separate unknown constant for every mode.
    n,t,k=a.shape
    eye=torch.eye(k,device=a.device,dtype=a.dtype).expand(n,-1,-1)
    power=eye
    sum_power=torch.zeros_like(step)
    rhs=torch.zeros_like(a[:,0])
    fluct=centered(a)
    for j in range(t-1,-1,-1):
        rhs+=(power@fluct[:,j,:,None]).squeeze(2)
        sum_power+=power
        power=power@step
    information=t*eye-sum_power@sum_power.transpose(1,2)/t
    return torch.linalg.solve(information+t*ridge*eye,rhs[:,:,None]).transpose(1,2)


def future(state, step):
    values=[]
    for _ in range(20):
        state=state@step.transpose(1,2)
        values.append(state)
    return torch.cat(values,1),state


class State:
    def __init__(self, x, flow, mode):
        self.flow,self.mode=flow,mode
        self.anchor_step=flow.step(x)
        a=flow.coefficients(x)
        a=a.flip(1) if mode=="reverse_prefix" else a
        self.value=invert(a,self.anchor_step)
        self.previous=None

    def design(self,j,h,b,p,step):
        if self.mode=="reset" and j:
            self.value=invert(self.flow.coefficients(h),self.flow.step(h))
        pred,self.value=future(self.value,step)
        z=None
        if j:
            q=centered(self.previous[:,10:]-self.flow.coefficients(h[:,:,10:]))
            base=self.flow.base(p,b)
            z=torch.cat((base,centered(pred)[:,None],self.flow.design(q,step,"forward",base)[:,2:]),1)
        self.previous=pred
        return pred,z


def ids(arm,total):
    if arm=="current":
        return np.asarray([0,1])
    if arm=="direct":
        return np.asarray([0,1,2])
    if arm=="parent":
        return np.r_[0,1,3:total]
    return np.arange(total)


@torch.inference_mode()
def collect(ds,role,seed,model,draw,flow):
    rows,grams=[],[]
    for batch in groups(ds.cases(200,role,seed),4):
        seq=ds.load(batch,200)
        x=seq[:,:,:20].contiguous()
        snaps=[]
        def save(t,h,p):
            assert torch.equal(h,snaps[-1][2] if snaps else x)
            snaps.append((h,draw.field,p))
        if role=="fit":
            predict_without_source_donors(model,x,10,batch,save)
        else:
            model(x,200,observe=save)
        states={mode:State(x,flow,mode) for mode in STATES}
        for j,(h,b,p) in enumerate(snaps):
            step=flow.step(p)
            y=seq[:,:,20*j+20:20*j+40]
            mse=(y-p).double().square().mean((1,2,3,4))
            actual=centered(flow.coefficients(y))
            target=centered(flow.coefficients(y-p))
            for mode,state in states.items():
                previous=state.previous
                pred,z=state.design(j,h,b,p,step)
                if j==0:
                    continue
                physical=centered(pred)
                # All state estimates have been computed before reading the actual previous residual.
                parent=centered(flow.coefficients((seq[:,:,20*j:20*j+20]-h)[:,:,10:]))
                estimate=centered(previous[:,10:]-flow.coefficients(h[:,:,10:]))
                vals=torch.stack([mse,actual.square().mean((1,2)),physical.square().mean((1,2)),(actual*physical).mean((1,2)),
                                  parent.square().mean((1,2)),estimate.square().mean((1,2)),(parent*estimate).mean((1,2))],1)
                a=torch.cat((z,target[:,None]),1).flatten(2)
                grams.extend((a@a.transpose(1,2)/(20*2*32*64)).cpu().numpy())
                for row,v in zip(batch,vals.tolist()):
                    rows.append(dict(seed=seed,role=role,condition=row["re"],file=row["file"],origin=row["start"],stage=min(j,3),
                                     window=j+1,state=mode,**dict(zip(("mse","actual","pred","dot","parent","estimate","parent_dot"),v))))
    return pd.DataFrame(rows),np.stack(grams)


def fit(rows,m,seed):
    regimes=sorted(rows[rows.role=="fit"].condition.unique())
    out,weights=[],{}
    for (stage,state),part in rows.groupby(["stage","state"]):
        for fold in range(6):
            excluded=regimes[fold::5] if fold<5 else []
            train=part[(part.role=="fit")&~part.condition.isin(excluded)]
            test=part[(part.role=="fit")&part.condition.isin(excluded)] if fold<5 else part[part.role=="dev"]
            freq=train.groupby("file").file.transform("size")*train.groupby("condition").file.transform("nunique")
            avg=np.average(m[train.index],axis=0,weights=1/freq)
            for arm in ARMS:
                col=ids(arm,len(avg)-1)
                xx=avg[np.ix_(col,col)]
                ridge=.04*np.maximum(np.diag(xx),np.diag(xx).max()*1e-8)
                w=np.linalg.solve(xx+np.diag(ridge)+np.eye(len(col))*1e-18,avg[col,-1])
                g=m[test.index][:,col]
                gain=2*g[:,:,-1]@w-np.einsum("i,nij,j->n",w,g[:,:,col],w)
                out.append(test.assign(arm=arm,fold=fold,gain=gain))
                if fold==5:
                    weights[f"{state}_{arm}_{stage}"]=w
    np.savez_compressed(ROOT/"weights"/f"full_residual_observed_rotation_{seed}.npz",**weights)
    return pd.concat(out,ignore_index=True)


class Release:
    def __init__(self,seed,state,arm):
        self.flow=FlowRotation()
        self.model=Forecast()
        self.draw=IssuedDraw(self.model.gain.path.native.native)
        self.model.gain.path.native=self.draw
        self.state,self.arm=state,arm
        with np.load(ROOT/"weights"/f"full_residual_observed_rotation_{seed}.npz") as arch:
            self.w={s:torch.tensor(arch[f"{state}_{arm}_{s}"],device="cuda") for s in (1,2,3)}
        self.col=torch.as_tensor(ids(arm,63),device="cuda")

    @torch.inference_mode()
    def __call__(self,x,horizon,observe=None):
        g=self.model.gain
        g.begin(x,horizon,self.model.mode)
        h=x
        state=State(x,self.flow,self.state)
        out=[]
        for j in range(horizon//20):
            assert torch.equal(h,g.path.strong.h)
            raw,f=g.predict(20*j,None,self.model.action)
            p=g.release(20*j,raw,f,self.model.cal,self.model.w,self.model.action)
            pred,z=state.design(j,h,self.draw.field,p,self.flow.step(p))
            if j:
                delta=self.flow.velocity(torch.einsum("bnth,n->bth",z[:,self.col],self.w[min(j,3)]))
                h=(p+delta).contiguous()
            else:
                h=p
            assert h.isfinite().all()
            g.path.strong.h=h
            if observe:
                observe(20*j,h)
            out.append(h)
        return torch.cat(out,2)


def score(ds,seed):
    raw=[]
    for state,arms in (("observed",ARMS),("reverse_prefix",("joint",)),("reset",("joint",))):
        for arm in arms:
            release=Release(seed,state,arm)
            name=state+"_"+arm
            for batch in groups(ds.cases(400,"dev"),4):
                s=ds.load(batch,400)
                calls=[]
                hook=release.draw.native.net.net.register_forward_pre_hook(lambda _,a:calls.append(int(a[1][0])))
                def see(t,h):
                    record(raw,"dipred",seed,"dev",name,batch,t,h,s[:,:,t+20:t+40])
                try:
                    release(s[:,:,:20].contiguous(),400,see)
                    assert calls==[99,66,33,0]*20
                finally:
                    hook.remove()
    d=pd.DataFrame(raw).assign(alpha=1.)
    root=ROOT/"results"
    d.to_csv(root/f"full_residual_observed_rotation_closed_{seed}.csv.gz",index=False)
    s=rollout_summary(d)
    s.to_csv(root/f"full_residual_observed_rotation_closed_summary_{seed}.csv",index=False)
    print(seed,s.query('condition=="equal_Re" and lo==21 and hi==200')[["arm","gain_pct"]].round(3).values.tolist(),flush=True)


@torch.inference_mode()
def check_and_cost(ds,flow):
    # A known travelling mode plus arbitrary static geometry must recover its terminal phase.
    torch.manual_seed(127)
    x=ds.load(ds.cases(200,"dev")[:1],200)[:,:,:20].contiguous()
    step=flow.step(x)
    vec=torch.randn(1,1,len(flow.tests),device="cuda",dtype=torch.float64)
    series,end=future(vec,step)
    constant=torch.randn_like(vec)
    fit=invert(series+constant,step,ridge=1e-9)
    recovered,_=future(fit,step)
    oracle,_=future(end,step)
    error=float((centered(recovered)-centered(oracle)).norm()/centered(oracle).norm())
    assert error<.001
    rows=[]
    for name in ("corrected","observed_joint","reset_joint"):
        model=Forecast() if name=="corrected" else Release(42,*name.split("_"))
        native=model.gain.path.native.native if name=="corrected" else model.draw.native
        calls=[]
        hook=native.net.net.register_forward_pre_hook(lambda _,a:calls.append(int(a[1][0])))
        try:
            result=model(x,200)
            assert result.isfinite().all() and calls==[99,66,33,0]*10
        finally:
            hook.remove()
        times=[]
        for j in range(14):
            torch.cuda.synchronize()
            if j==2:
                torch.cuda.reset_peak_memory_stats()
            tick=perf_counter()
            model(x,200)
            torch.cuda.synchronize()
            if j>=2:
                times.append(1000*(perf_counter()-tick))
        rows.append(dict(arm=name,device=torch.cuda.get_device_name(),calls=len(calls),
                         learned_coefficients=0 if name=="corrected" else sum(w.numel() for w in model.w.values()),
                         median_ms=float(np.median(times)),p90_ms=float(np.percentile(times,90)),
                         peak_mib=torch.cuda.max_memory_allocated()/2**20))
        del model
    path=ROOT/"results/full_residual_observed_rotation_audit.json"
    path.write_text(json.dumps(dict(moving_wave_reconstruction_relative=error,H200=rows),indent=2)+"\n")


if __name__=="__main__":
    configure("cuda")
    src,dev=Episodes("dipred","fit"),Episodes("dipred","dev")
    model=Forecast()
    draw=IssuedDraw(model.gain.path.native.native)
    model.gain.path.native=draw
    flow=FlowRotation()
    d,dm=collect(dev,"dev",42,model,draw,flow)
    rows=[]
    for seed in (42,7):
        r,m=collect(src,"fit",seed,model,draw,flow)
        rows.append(fit(pd.concat((r,d.assign(seed=seed)),ignore_index=True),np.concatenate((m,dm)),seed))
        del r,m
        score(dev,seed)
    res=pd.concat(rows,ignore_index=True)
    root=ROOT/"results"
    res.to_csv(root/"full_residual_observed_rotation_shared.csv.gz",index=False)
    s=summary(res,["state","arm","seed","role"],["mse","gain","actual","pred","dot","parent","estimate","parent_dot"])
    s["gain_pct"]=100*s.gain/s.mse
    s["physical_cosine"]=s["dot"]/np.sqrt(s.actual*s.pred).clip(lower=1e-20)
    s["parent_cosine"]=s.parent_dot/np.sqrt(s.parent*s.estimate).clip(lower=1e-20)
    s.to_csv(root/"full_residual_observed_rotation_shared_summary.csv",index=False)
    check_and_cost(dev,flow)
