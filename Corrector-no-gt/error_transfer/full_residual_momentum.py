"""Use measured weak momentum balance and its time integral to estimate signed errors on a single flow forecast."""

import numpy as np
import pandas as pd
import torch
from .data import Episodes, ROOT, groups
from .full_residual_learned_release import summarize as rollout_summary
from .full_residual_matched_age import predict_without_source_donors
from .metrics import record
from .single_forecast import Forecast
from .stacked_transport import IssuedDraw
from wake_audit.evaluate import configure


DT_OVER_DX = .02/.003421664
RADII = (5,9)
LAGS = (4,10)
KINEMATIC = 6
ARMS = ("motion","endpoints","ordered","reverse","measured_flux")
OFFSETS = {arm: KINEMATIC+4*i for i,arm in enumerate(ARMS[1:])}


def dx(v):
    return (v.roll(-1,-1)-v.roll(1,-1))*.5


def dy(v):
    # The physical y grid decreases with array row.
    return (v.roll(1,-2)-v.roll(-1,-2))*.5


def centered(a):
    return a-a.mean(1,keepdim=True)


class WeakMomentum:
    def __init__(self, radius, device="cuda"):
        yy,xx = torch.meshgrid(torch.arange(32,device=device,dtype=torch.float64),
                               torch.arange(64,device=device,dtype=torch.float64),indexing="ij")
        stride = (radius+1)//2
        bumps = []
        for y in range(radius+1,32-radius-1,stride):
            for x in range(radius+1,64-radius-1,stride):
                d2 = ((yy-y).square()+(xx-x).square())/radius**2
                bumps.append((1-d2).clamp_min(0).pow(4))
        phi = torch.stack(bumps)
        tests = torch.stack((dy(phi),-dx(phi)),1)
        assert (dx(tests[:,0])+dy(tests[:,1])).abs().max()<1e-12
        assert tests[:,:,0].abs().max()==0 and tests[:,:,-1].abs().max()==0
        assert tests[:,:,:,0].abs().max()==0 and tests[:,:,:,-1].abs().max()==0
        # Orthonormal tests make coefficient error reduction equal to the physical-space reduction.
        flat = tests.flatten(1)
        eig, vec = torch.linalg.eigh(flat@flat.T)
        keep = eig>eig.max()*1e-7
        flat = (vec[:,keep].T@flat)/eig[keep,None].sqrt()
        torch.testing.assert_close(flat@flat.T,torch.eye(len(flat),device=device,dtype=flat.dtype),atol=1e-9,rtol=1e-9)
        tests = flat.reshape(-1,2,32,64)
        u,v = tests.unbind(1)
        # Integral of (u tensor u) : grad(psi); pressure vanishes for compact solenoidal psi.
        self.gradient = torch.stack((dx(u),dy(u)+dx(v),dy(v)),1).flatten(1).float()
        self.tests = flat.float()

    def moments(self,velocity):
        n,c,t,h,w = velocity.shape
        u,v = velocity.unbind(1)
        flux = torch.stack((u.square(),u*v,v.square()),2).flatten(2) @ self.gradient.T
        coeffs = velocity.transpose(1,2).reshape(n,t,-1) @ self.tests.T
        return coeffs,flux*DT_OVER_DX

    def synthesize(self, coefficients):
        return (coefficients@self.tests).reshape(len(coefficients),20,2,32,64).transpose(1,2)


def intervals(a, f):
    mid = .5*(f[:,1:]+f[:,:-1])
    antiderivative = torch.cat((torch.zeros_like(f[:,:1]),mid.cumsum(1)),1)
    da, force, edge = [],[],[]
    for lag in LAGS:
        old = slice(20-lag,40-lag)
        da.append(a[:,20:]-a[:,old])
        force.append(antiderivative[:,20:]-antiderivative[:,old])
        edge.append(.5*lag*(f[:,20:]+f[:,old]))
    return da,force,edge


def features(operator,h,p,b,truth=None):
    ap,fp = operator.moments(torch.cat((h,p),2))
    ab,fb = operator.moments(torch.cat((h,b),2))
    dp,pf,pe = intervals(ap,fp)
    db,bf,be = intervals(ab,fb)
    motion = [ap[:,20:],ab[:,20:],*dp,*db]
    ordered = pf+bf
    arms = {"motion":motion,"ordered":ordered,"endpoints":pe+be,"reverse":[v.flip(1) for v in ordered]}
    physical = None
    if truth is not None:
        at,ft = operator.moments(truth)
        diff,true_flux,_ = intervals(at,ft)
        # Replace the proposed-path flux by measured flux. Last two columns retain the original native flux.
        arms["measured_flux"] = true_flux+bf
        physical = (at[:,20:]-ap[:,20:], diff, true_flux, pf)
    return {k:torch.stack([centered(v) for v in z],1) for k,z in arms.items()},physical


def indices(arm):
    features = list(range(KINEMATIC))
    if arm!="motion":
        features.extend(range(OFFSETS[arm],OFFSETS[arm]+4))
    return features


@torch.inference_mode()
def collect(model, draw, ds, role, seed, operators):
    rows, stats, budgets = [],[],[]
    for batch in groups(ds.cases(200,role,seed),4):
        seq = ds.load(batch,200)
        obs = seq[:,:,:20].contiguous()
        snapshots = []
        def save(t,h,p):
            assert torch.equal(h,snapshots[-1][2] if snapshots else obs)
            snapshots.append((h,draw.field,p))
        if role=="fit":
            predict_without_source_donors(model,obs,10,batch,save)
        else:
            model(obs,200,observe=save)
        for j in range(1,10):
            h,b,p = snapshots[j]
            truth = seq[:,:,20*j:20*j+40]
            mse = (truth[:,:,20:]-p).double().square().mean((1,2,3,4))
            for radius,operator in operators.items():
                z,(e,deltas,real_flux,pred_flux) = features(operator,h,p,b,truth)
                e = centered(e)
                arr = torch.cat((*[z[k] for k in ARMS],e[:,None]),1).flatten(2).double()
                gram = (arr@arr.transpose(1,2))/(20*2*32*64)
                stats.extend(gram.cpu().numpy())
                for row,err in zip(batch,mse.tolist()):
                    rows.append(dict(role=role,seed=seed,window=j+1,radius=radius,file=row["file"],
                                     origin=row["start"],condition=row["re"],mse=err))
                for lag,da,fr,fp in zip(LAGS,deltas,real_flux,pred_flux):
                    for name,force in (("measured",fr),("issued",fp)):
                        # Both diagnostics measure signed physical increments after subtracting temporal mean.
                        a,f = centered(da).double(),centered(force).double()
                        values = torch.stack([v.mean((1,2)) for v in (a.square(),f.square(),a*f,(a-f).square())],1)
                        for row,nums in zip(batch,values.tolist()):
                            budgets.append(dict(role=role,seed=seed,window=j+1,radius=radius,lag=lag,flux=name,
                                                file=row["file"],origin=row["start"],condition=row["re"],
                                                **dict(zip(("increment","force","dot","defect"),nums))))
    return pd.DataFrame(rows), np.stack(stats), pd.DataFrame(budgets)


def fit(rows, grams):
    regimes = sorted(rows[rows.role=="fit"].condition.unique())
    weights, output = {}, []
    rows = rows.assign(stage=np.minimum(3,rows.window-1))
    for (radius,stage),part in rows.groupby(["radius","stage"]):
        for fold in range(6):
            excluded = regimes[fold::5] if fold<5 else []
            src = part[(part.role=="fit")&~part.condition.isin(excluded)]
            test = part[(part.role=="fit")&part.condition.isin(excluded)] if fold<5 else part[part.role=="dev"]
            freq = src.groupby("file").file.transform("size")*src.groupby("condition").file.transform("nunique")
            m = np.average(grams[src.index],axis=0,weights=1/freq)
            for arm in ARMS:
                ids = indices(arm)
                xx = m[np.ix_(ids,ids)]
                ridge=.04*np.maximum(np.diag(xx),np.diag(xx).mean()*1.e-4)
                w=np.linalg.solve(xx+np.diag(ridge)+np.eye(len(ids))*1e-18,m[ids,-1])
                if fold==5 and arm!="measured_flux":
                    weights[f"r{radius}_{arm}_s{stage}"] = w.astype("float32")
                a = grams[test.index][:,ids]
                gain = 2*(a[:,:,-1]@w)-np.einsum("i,nij,j->n",w,a[:,:,ids],w)
                output.append(test.assign(fold=fold,arm=arm,gain=gain,projection_energy=grams[test.index,-1,-1]))
    return pd.concat(output,ignore_index=True),weights


def summary(d, groups_by, cols):
    output=[]
    for label,subset in (("2",d[d.window==2]),("5",d[d.window==5]),("2-10",d)):
        re=subset.groupby(groups_by+["condition","file"])[cols].mean().groupby(groups_by+["condition"]).mean()
        eq=re.groupby(groups_by).mean().assign(condition="equal_Re").set_index("condition",append=True)
        output.append(pd.concat((re,eq)).reset_index().assign(windows=label))
    return pd.concat(output,ignore_index=True)


class Release:
    def __init__(self, seed, radius, arm):
        self.model = Forecast()
        self.draw = IssuedDraw(self.model.gain.path.native.native)
        self.model.gain.path.native = self.draw
        self.operator = WeakMomentum(radius)
        self.arm = arm
        with np.load(ROOT/"weights"/f"full_residual_momentum_{seed}.npz") as arch:
            self.weights={k:torch.as_tensor(arch[f"r{radius}_{arm}_s{k}"],device="cuda") for k in (1,2,3)}

    @torch.inference_mode()
    def __call__(self,x,horizon,callback=None):
        g=self.model.gain
        g.begin(x,horizon,self.model.mode)
        h=x
        fields=[]
        for j in range(horizon//20):
            assert torch.equal(h,g.path.strong.h)
            raw,f=g.predict(20*j,None,self.model.action)
            p=g.release(20*j,raw,f,self.model.cal,self.model.w,self.model.action)
            if j:
                z,_=features(self.operator,h,p,self.draw.field)
                basis=z["motion"] if self.arm=="motion" else torch.cat((z["motion"],z[self.arm]),1)
                coeff=torch.einsum("nfth,f->nth",basis,self.weights[min(j,3)])
                h=(p+self.operator.synthesize(coeff)).contiguous()
            else:
                h=p
            assert h.isfinite().all()
            g.path.strong.h=h
            fields.append(h)
            if callback is not None:
                callback(20*j,h)
        return torch.cat(fields,2)


def rollout(ds, seed):
    records=[]
    for radius in RADII:
        for arm in ("motion","ordered","reverse","endpoints"):
            model=Release(seed,radius,arm)
            name=f"r{radius}_{arm}"
            for batch in groups(ds.cases(400,"dev"),4):
                seq=ds.load(batch,400)
                calls=[]
                hook=model.draw.native.net.net.register_forward_pre_hook(lambda _,args:calls.append(int(args[1][0])))
                def observe(t,v):
                    record(records,"dipred",seed,"dev",name,batch,t,v,seq[:,:,20+t:40+t])
                try:
                    model(seq[:,:,:20].contiguous(),400,observe)
                    assert calls==[99,66,33,0]*20
                finally:
                    hook.remove()
    d=pd.DataFrame(records).assign(alpha=1.)
    root=ROOT/"results"
    d.to_csv(root/f"full_residual_momentum_closed_{seed}.csv.gz",index=False)
    table=rollout_summary(d)
    table.to_csv(root/f"full_residual_momentum_closed_summary_{seed}.csv",index=False)
    print(table.query('condition=="equal_Re" and lo==21 and hi==200')[["arm","gain_pct"]].round(3).to_string(index=False),flush=True)


def main():
    source,dev=Episodes("dipred","fit"),Episodes("dipred","dev")
    model=Forecast()
    draw=IssuedDraw(model.gain.path.native.native)
    model.gain.path.native=draw
    operators={r:WeakMomentum(r) for r in RADII}
    d,dm,db=collect(model,draw,dev,"dev",42,operators)
    outcomes,budgets=[],[]
    root=ROOT/"results"
    for seed in (42,7):
        s,sm,sb=collect(model,draw,source,"fit",seed,operators)
        records=pd.concat((s,d.assign(seed=seed)),ignore_index=True)
        out,w=fit(records,np.concatenate((sm,dm)))
        outcomes.append(out)
        budgets.extend((sb,db.assign(seed=seed)))
        np.savez_compressed(ROOT/"weights"/f"full_residual_momentum_{seed}.npz",**w)
        rollout(dev,seed)
    out=pd.concat(outcomes,ignore_index=True)
    out.to_csv(root/"full_residual_momentum_shared.csv.gz",index=False)
    table=summary(out,["role","seed","radius","arm"],["mse","gain","projection_energy"])
    table["gain_pct"]=100*table.gain/table.mse
    table["projection_pct"]=100*table.projection_energy/table.mse
    table.to_csv(root/"full_residual_momentum_shared_summary.csv",index=False)
    d=pd.concat(budgets,ignore_index=True)
    d.to_csv(root/"full_residual_momentum_balance.csv.gz",index=False)
    table=summary(d,["role","seed","radius","lag","flux"],["increment","force","dot","defect"])
    table["cosine"]=table["dot"]/np.sqrt(table.increment*table.force).clip(lower=1e-20)
    table["unit_gain_pct"]=100*(1-table.defect/table.increment)
    table.to_csv(root/"full_residual_momentum_balance_summary.csv",index=False)


if __name__=="__main__":
    configure("cuda")
    main()
