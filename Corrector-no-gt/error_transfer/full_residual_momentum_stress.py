"""Separate true signed velocity error from its quadratic stress in the weak momentum equation."""
import json
import numpy as np
import pandas as pd
import torch
from .data import Episodes, ROOT, groups
from .full_residual_matched_age import predict_without_source_donors
from .full_residual_momentum import DT_OVER_DX, WeakMomentum, centered, intervals, summary
from .single_forecast import Forecast
from .stacked_transport import IssuedDraw
from wake_audit.evaluate import configure


FIELDS = ("signed","quadratic","quadratic_diagonal","joint_shear","measured_total","future_mean",
          "other_origin","past_mean","initial_cov","published_cov")
ARMS = {"current":(), **{s:(s,) for s in FIELDS}, "signed_and_quadratic":("signed","quadratic"),
        "diag_and_shear":("quadratic_diagonal","joint_shear"), "legal_cov":("initial_cov","published_cov")}
BASE = 8
WIDTH = 3


def stress(operator,e):
    u,v = e.unbind(1)
    grad = operator.gradient.reshape(len(operator.tests),3,-1)
    diag = u.square().flatten(2)@grad[:,0].T + v.square().flatten(2)@grad[:,2].T
    shear = (u*v).flatten(2)@grad[:,1].T
    return diag*DT_OVER_DX, shear*DT_OVER_DX


def integrals(v):
    middle = .5*(v[:,1:]+v[:,:-1])
    integral = torch.cat((torch.zeros_like(v[:,:1]),middle.cumsum(1)),1)
    now = integral[:,20:]
    return [centered(now-integral[:,19:20]),centered(now-integral[:,16:36]),centered(now-integral[:,10:30])]


@torch.inference_mode()
def collect(ds,role,seed,model,draw,operator):
    rows, grams = [], []
    residual_check = 0.
    for batch in groups(ds.cases(200,role,seed), 4 if role=="fit" else 2):
        assert len({r["file"] for r in batch})==1
        seq=ds.load(batch,200)
        x=seq[:,:,:20].contiguous()
        snaps=[]
        def keep(t,h,p):
            assert torch.equal(h,snaps[-1][2] if snaps else x)
            snaps.append((h,draw.field,p))
        if role=="fit":
            predict_without_source_donors(model,x,10,batch,keep)
        else:
            model(x,200,observe=keep)
        initial_ac=x.double()-x.double().mean(2,keepdim=True)
        initial_cov=sum(stress(operator,initial_ac)).mean(1,keepdim=True)
        for j in range(1,10):
            h,b,p=snaps[j]
            issued=torch.cat((h,p),2).double()
            true=seq[:,:,20*j:20*j+40].double()
            e=true-issued
            pa,pf=operator.moments(issued)
            ba,bf=operator.moments(torch.cat((h,b),2).double())
            ta,tf=operator.moments(true)
            diag,shear=stress(operator,e)
            quadratic=diag+shear
            # Compute the bilinear term without subtracting two large, nearly equal fluxes.
            u,v=issued.unbind(1)
            eu,ev=e.unbind(1)
            products=torch.stack((2*u*eu,u*ev+v*eu,2*v*ev),2).flatten(2)
            signed=(products@operator.gradient.T)*DT_OVER_DX
            delta=(tf-pf-signed-quadratic).abs().max().item()
            residual_check=max(residual_check,delta)
            assert delta<1e-8,(batch[0]["file"],j,delta)
            def constant(field):
                return field.expand(-1,40,-1)
            pac=issued-issued.unflatten(2,(2,20)).mean(3,keepdim=True).expand(-1,-1,-1,20,-1,-1).flatten(2,3)
            legal=sum(stress(operator,pac)).mean(1,keepdim=True)
            fields=dict(signed=signed,quadratic=quadratic,quadratic_diagonal=diag,joint_shear=shear,
                        measured_total=tf-pf,future_mean=constant(quadratic[:,20:].mean(1,keepdim=True)),
                        other_origin=quadratic.roll(1,0),past_mean=constant(quadratic[:,:20].mean(1,keepdim=True)),
                        initial_cov=constant(initial_cov),published_cov=constant(legal))
            # The current-only control sees both proposed waves, their temporal changes, and both resolved flux integrals.
            dp,_,_=intervals(pa,pf)
            db,_,_=intervals(ba,bf)
            base=[centered(pa[:,20:]),centered(ba[:,20:]),*[centered(v) for v in dp+db],
                  integrals(pf)[0],integrals(bf)[0]]
            target=centered(ta[:,20:]-pa[:,20:])
            z=torch.stack(base+[v for name in FIELDS for v in integrals(fields[name])]+[target],1).flatten(2).double()
            assert z.size(1)==BASE+WIDTH*len(FIELDS)+1
            grams.extend((z@z.transpose(1,2)/(20*2*32*64)).cpu().numpy())
            for row,m in zip(batch,e[:,:,20:].double().square().mean((1,2,3,4)).tolist()):
                rows.append(dict(role=role,seed=seed,condition=row["re"],file=row["file"],origin=row["start"],
                                 window=j+1,stage=min(j,3),mse=m))
    return pd.DataFrame(rows),np.stack(grams),residual_check


def fit(rows,grams):
    regimes=sorted(rows[rows.role=="fit"].condition.unique())
    records=[]
    for stage, part in rows.groupby("stage"):
        for fold in range(6):
            excluded=regimes[fold::5] if fold<5 else []
            fit=part[(part.role=="fit")&~part.condition.isin(excluded)]
            test=part[(part.role=="fit")&part.condition.isin(excluded)] if fold<5 else part[part.role=="dev"]
            assert not set(fit.file)&set(test.file)
            freq=fit.groupby("file").file.transform("size")*fit.groupby("condition").file.transform("nunique")
            avg=np.average(grams[fit.index],axis=0,weights=1/freq)
            for arm,names in ARMS.items():
                ids=list(range(BASE))+[BASE+WIDTH*FIELDS.index(s)+k for s in names for k in range(WIDTH)]
                xx=avg[np.ix_(ids,ids)]
                w=np.linalg.solve(xx+np.diag(.04*np.maximum(np.diag(xx),np.diag(xx).max()*1e-9))+np.eye(len(ids))*1e-19,
                                  avg[ids,-1])
                m=grams[test.index][:,ids]
                gain=2*m[:,:,-1]@w-np.einsum("i,nij,j->n",w,m[:,:,ids],w)
                records.append(test.assign(fold=fold,arm=arm,gain=gain))
    return pd.concat(records,ignore_index=True)


if __name__=="__main__":
    configure("cuda")
    source=Episodes("dipred","fit")
    dev=Episodes("dipred","dev")
    model=Forecast()
    draw=IssuedDraw(model.gain.path.native.native)
    model.gain.path.native=draw
    operator=WeakMomentum(5)
    operator.tests=operator.tests.double()
    operator.gradient=operator.gradient.double()
    d,dm,dev_difference=collect(dev,"dev",42,model,draw,operator)
    results=[]
    audit={"dev":dev_difference}
    for seed in (42,7):
        r,m,audit[str(seed)]=collect(source,"fit",seed,model,draw,operator)
        records=pd.concat((r,d.assign(seed=seed)),ignore_index=True)
        results.append(fit(records,np.concatenate((m,dm))))
    root=ROOT/"results"
    z=pd.concat(results,ignore_index=True)
    z.to_csv(root/"full_residual_momentum_stress_records.csv.gz",index=False)
    s=summary(z,["role","seed","arm"],["mse","gain"])
    s["gain_pct"]=100*s.gain/s.mse
    keys=["role","seed","condition","windows"]
    s=s.join(s[s.arm=="current"].set_index(keys).gain_pct.rename("current_pct"),on=keys)
    s["increment_pct"]=s.gain_pct-s.current_pct
    s.to_csv(root/"full_residual_momentum_stress_summary.csv",index=False)
    (root/"full_residual_momentum_stress_audit.json").write_text(json.dumps(dict(
         max_product_identity_abs=audit, tests=len(operator.tests), cell_dt_over_dx=DT_OVER_DX,
         forecast_windows=10*(24+2*184), additional_native_calls=0),indent=2)+"\n")
    print(s.query('condition=="equal_Re" and windows=="2-10"').pivot_table(index="arm",columns=["role","seed"],
                                                                          values="increment_pct").round(3).to_string())
