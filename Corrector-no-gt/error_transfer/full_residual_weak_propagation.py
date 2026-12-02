"""Transport the ten previous signed error fields through the energy-preserving part of the weak flow linearization."""
import json
import numpy as np
import pandas as pd
import torch
from .data import Episodes, ROOT, groups
from .full_residual_learned_release import summarize as rollout_summary
from .full_residual_matched_age import predict_without_source_donors
from .full_residual_momentum import WeakMomentum,DT_OVER_DX,centered,summary
from .full_residual_native_tangent import wave
from .full_residual_spatial_response import cosine_basis
from .full_residual_wave_assimilation import Estimate
from .metrics import record
from .single_forecast import Forecast
from .stacked_transport import IssuedDraw
from wake_audit.evaluate import configure


DRIVERS=("measured","other_origin","issued","estimated")
ARMS=("time","forward","backward")
LEADS=6


class FlowRotation:
    def __init__(self):
        weak=WeakMomentum(5)
        self.tests=weak.tests.double()
        self.gradient=weak.gradient.reshape(len(self.tests),3,-1).double()
        self.clock=cosine_basis(20,"cuda")[:LEADS]*20**.5

    def coefficients(self,v):
        return v.transpose(1,2).flatten(2).double()@self.tests.T

    def velocity(self,a):
        return (a@self.tests).reshape(len(a),20,2,32,64).transpose(1,2).float()

    def step(self,p):
        # Differentiate (u^2,uv,v^2) in every basis direction, holding the proposed mean flow fixed.
        u,v=p.mean(2).flatten(2).double().unbind(1)
        gxx,gxy,gyy=self.gradient.unbind(1)
        u,v=u[:,None],v[:,None]
        derivative=torch.cat((2*u*gxx+v*gxy, u*gxy+2*v*gyy),-1)@self.tests.T
        skew=.5*DT_OVER_DX*(derivative-derivative.transpose(1,2))
        eye=torch.eye(len(self.tests),device=p.device,dtype=torch.float64)
        return torch.linalg.solve(eye-.5*skew,eye+.5*skew)

    def design(self,q,step,arm,base):
        if arm=="time":
            path=q[:,None].expand(-1,20,-1,-1)
        else:
            # Coefficients are row vectors. First transport each input to the parent's final time.
            forward=step.transpose(1,2) if arm=="forward" else step
            aligned=q.clone()
            for end in range(1,10):
                aligned[:,:end]=aligned[:,:end]@forward
            future=[]
            for t in range(20):
                aligned=aligned@forward
                future.append(aligned)
            path=torch.stack(future,1)
        # Shared time readout for all spatial tests; the direction of spatial transport changes by arm.
        feat=torch.einsum("btsk,lt->bsltk",path,self.clock).flatten(1,2)
        feat=feat-feat.mean(2,keepdim=True)
        return torch.cat((base,feat),1)

    def base(self,p,b):
        return torch.stack((centered(self.coefficients(p)),centered(self.coefficients(b))),1)


@torch.inference_mode()
def gather(ds,role,seed,model,draw,encoder,flow):
    rows,grams=[],[]
    max_norm_gap=0.
    for batch in groups(ds.cases(200,role,seed),4 if role=="fit" else 2):
        assert len({row["file"] for row in batch})==1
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
        state=encoder.initial(x)
        for j in range(1,10):
            h,b,p=snaps[j]
            prev,old_b,_=snaps[j-1]
            past=flow.coefficients(wave((seq[:,:,20*j:20*j+20]-h)[:,:,10:]))
            signed=flow.coefficients(wave((h-old_b)[:,:,10:]))
            estimate=encoder.predict(encoder.design(state,prev,h,j,True),j,True)
            estimated=flow.coefficients(encoder.grid.decode(estimate))
            truth=seq[:,:,20*j+20:20*j+40]-p
            target=centered(flow.coefficients(truth))
            mse=truth.double().square().mean((1,2,3,4)).tolist()
            step=flow.step(p)
            eye=torch.eye(step.size(-1),device=p.device,dtype=step.dtype)
            max_norm_gap=max(max_norm_gap,float((step@step.transpose(1,2)-eye).abs().max()))
            base=flow.base(p,b)
            for driver,q in zip(DRIVERS,(past,past.roll(1,0),signed,estimated)):
                for arm in ARMS:
                    z=flow.design(q,step,arm,base)
                    v=torch.cat((z,target[:,None]),1).flatten(2)
                    grams.extend((v@v.transpose(1,2)/(20*2*32*64)).cpu().numpy())
                    for row,err in zip(batch,mse):
                        rows.append(dict(role=role,seed=seed,file=row["file"],condition=row["re"],origin=row["start"],
                                         window=j+1,stage=min(j,3),arm=arm,driver=driver,mse=err))
    assert max_norm_gap<1e-10
    return pd.DataFrame(rows),np.stack(grams),max_norm_gap


def fit(rows,grams,seed):
    regimes=sorted(rows[rows.role=="fit"].condition.unique())
    weights,records={},[]
    for (stage,driver,arm),part in rows.groupby(["stage","driver","arm"]):
        for fold in range(6):
            excluded=regimes[fold::5] if fold<5 else []
            train=part[(part.role=="fit")&~part.condition.isin(excluded)]
            test=part[(part.role=="fit")&part.condition.isin(excluded)] if fold<5 else part[part.role=="dev"]
            assert not set(train.file)&set(test.file)
            freq=train.groupby("file").file.transform("size")*train.groupby("condition").file.transform("nunique")
            m=np.average(grams[train.index],axis=0,weights=1/freq)
            for name,ids in ((arm,np.arange(m.shape[0]-1)),("current",np.arange(2))):
                if name=="current" and arm!="time":
                    continue
                xx=m[np.ix_(ids,ids)]
                diag=np.diag(xx)
                w=np.linalg.solve(xx+np.diag(.04*np.maximum(diag,diag.max()*1e-8))+np.eye(len(ids))*1e-18,m[ids,-1])
                if fold==5 and driver in ("estimated","issued"):
                    weights[f"{driver}_{name}_{stage}"]=w.copy()
                a=grams[test.index][:,ids]
                gain=2*a[:,:,-1]@w-np.einsum("i,nij,j->n",w,a[:,:,ids],w)
                records.append(test.assign(arm=name,fold=fold,gain=gain))
    np.savez_compressed(ROOT/"weights"/f"full_residual_weak_propagation_{seed}.npz",**weights)
    return pd.concat(records,ignore_index=True)


class Release:
    def __init__(self,seed,driver,arm):
        self.model=Forecast()
        self.draw=IssuedDraw(self.model.gain.path.native.native)
        self.model.gain.path.native=self.draw
        self.flow=FlowRotation()
        self.driver,self.arm=driver,arm
        self.encoder=None
        if driver=="estimated" and arm!="current":
            self.encoder=Estimate(seed,"ordered")
            self.encoder.load(seed)
        with np.load(ROOT/"weights"/f"full_residual_weak_propagation_{seed}.npz") as arch:
            self.weights={s:torch.tensor(arch[f"{driver}_{arm}_{s}"],device="cuda") for s in (1,2,3)}

    @torch.inference_mode()
    def __call__(self,x,horizon,observe=None):
        g=self.model.gain
        g.begin(x,horizon,self.model.mode)
        old_h=old_b=None
        h=x
        state=self.encoder.initial(x) if self.encoder is not None else None
        out=[]
        for j in range(horizon//20):
            assert torch.equal(h,g.path.strong.h)
            raw,f=g.predict(20*j,None,self.model.action)
            p=g.release(20*j,raw,f,self.model.cal,self.model.w,self.model.action)
            b=self.draw.field
            if j:
                z=self.flow.base(p,b)
                if self.arm!="current":
                    if self.driver=="estimated":
                        est=self.encoder.predict(self.encoder.design(state,old_h,h,j,True),j,True)
                        q=self.flow.coefficients(self.encoder.grid.decode(est))
                    else:
                        q=self.flow.coefficients(wave((h-old_b)[:,:,10:]))
                    step=self.flow.step(p) if self.arm!="time" else None
                    z=self.flow.design(q,step,self.arm,z)
                delta=self.flow.velocity(torch.einsum("bnth,n->bth",z,self.weights[min(j,3)]))
                v=(p+delta).contiguous()
            else:
                v=p
            assert v.isfinite().all()
            old_h,old_b=h,b
            h=g.path.strong.h=v
            if observe:
                observe(20*j,v)
            out.append(v)
        return torch.cat(out,2)


def rollout(ds,seed):
    rows=[]
    for driver,arms in (("estimated",("current",*ARMS)),("issued",ARMS)):
        for arm in arms:
            release=Release(seed,driver,arm)
            name=driver+"_"+arm
            for batch in groups(ds.cases(400,"dev"),4):
                seq=ds.load(batch,400)
                calls=[]
                hook=release.draw.native.net.net.register_forward_pre_hook(lambda _,a:calls.append(int(a[1][0])))
                def see(t,v):
                    record(rows,"dipred",seed,"dev",name,batch,t,v,seq[:,:,20+t:40+t])
                try:
                    release(seq[:,:,:20].contiguous(),400,see)
                    assert calls==[99,66,33,0]*20
                finally:
                    hook.remove()
    d=pd.DataFrame(rows).assign(alpha=1.)
    root=ROOT/"results"
    d.to_csv(root/f"full_residual_weak_propagation_closed_{seed}.csv.gz",index=False)
    s=rollout_summary(d)
    s.to_csv(root/f"full_residual_weak_propagation_closed_summary_{seed}.csv",index=False)
    print("closed",seed,s.query('condition=="equal_Re" and lo==21 and hi==200')[["arm","gain_pct"]].round(3).values.tolist(),flush=True)


if __name__=="__main__":
    configure("cuda")
    model=Forecast()
    draw=IssuedDraw(model.gain.path.native.native)
    model.gain.path.native=draw
    source,dev=Episodes("dipred","fit"),Episodes("dipred","dev")
    flow=FlowRotation()
    results,audit=[],{}
    for seed in (42,7):
        encoder=Estimate(seed,"ordered")
        encoder.load(seed)
        r,m,audit[f"fit_{seed}"]=gather(source,"fit",seed,model,draw,encoder,flow)
        d,dm,audit[f"dev_{seed}"]=gather(dev,"dev",seed,model,draw,encoder,flow)
        res=fit(pd.concat((r,d),ignore_index=True),np.concatenate((m,dm)),seed)
        results.append(res)
        del r,m,d,dm
        print("fitted",seed,flush=True)
        rollout(dev,seed)
    root=ROOT/"results"
    d=pd.concat(results,ignore_index=True)
    d.to_csv(root/"full_residual_weak_propagation_shared.csv.gz",index=False)
    s=summary(d,["role","seed","driver","arm"],["mse","gain"])
    s["gain_pct"]=100*s.gain/s.mse
    s.to_csv(root/"full_residual_weak_propagation_shared_summary.csv",index=False)
    (root/"full_residual_weak_propagation_audit.json").write_text(json.dumps(dict(
        max_orthogonality_error=audit,weak_spatial_modes=len(flow.tests),full_velocity_frames_per_parent=10,
        lead_readout_basis=LEADS,extra_native_draws_per_trajectory=0),indent=2)+"\n")
