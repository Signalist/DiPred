"""An original-separated reliability comparator on three actual point forecasts."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from audit_coverage import write
from audit_exact_originals import draws as bootstrap_draws, interval
from audit_after_history import released
from blend_data import HERE, load_issued
from blend_state_model import build, pool
from fit_blend import OUT as FIT, constants, draws, fit_one
from fit_dynamic import setup
from fit_history_action import OUT as HISTORY, history_batch
from fit_phase import GZIP, output_rows, save
from kinematics_data import digest
from score_blend import METRICS, file_view
from score_phase import pairs

OUT=HERE/"reliability"
SEED=42
STEPS=240
CANDIDATES=("history_signed","signed","native_staged")
ARMS=("learned_constant","motion_reliability","signed_reliability")


def rms(x,axes):
    return x.square().mean(axes).clamp_min(1e-20).sqrt()


def predictors(raw,index,h,s):
    return torch.stack((h,s,raw["n"][index]),dim=1)


def representation(raw,index,forecasts):
    x=raw["x"][index]
    q=forecasts
    a=(1,2,3,4)
    scale=rms(x,a).clamp_min(.003)
    fluct=rms(x-x.mean(2,True),a)
    v1=rms(x.diff(dim=2),a)
    v4=rms(x[:,:,4:]-x[:,:,:-4],a)
    old=(raw["rate"][index]/2, (fluct/scale).asinh(),(v1/scale).asinh(),(v4/scale).asinh(),
         (v1/v4.clamp_min(1e-7)).asinh(),
         (rms(x[:,:,-4:]-x[:,:,-4:].mean(2,True),a)/scale).asinh())
    pairs_=(q[:,1]-q[:,0],q[:,2]-q[:,0],q[:,2]-q[:,1])
    d=[(rms(u,a)/scale).asinh() for u in pairs_]
    observed=[]
    for speed in (raw["signed"][index],raw["motion"][index]):
        evidence=[(rms(speed,a)/scale).asinh()]
        for state in pairs_:
            query=pool(state[:,:,:4])
            numerator=(query*speed).mean(a)
            magnitude=rms(query,a)*rms(speed,a)
            evidence.append(numerator/magnitude.clamp_min(1e-14))
        observed.append(torch.stack((*old,*d,*evidence),dim=1))
    assert observed[0].shape==observed[1].shape and observed[0].isfinite().all()
    return {"motion_reliability":observed[1],"signed_reliability":observed[0],
            "learned_constant":torch.zeros_like(observed[0])}


def geometry(y,p):
    n=len(y)
    r=(y[:,None]-p).reshape(n,3,-1).double()
    return (torch.bmm(r,r.transpose(1,2))/r.shape[-1]).float()


def fit(folder,x,g,objective,mode):
    folder.mkdir(exist_ok=True)
    average=x.mean(0)
    width=x.std(0,unbiased=False).clamp_min(1e-3)
    X=((x-average)/width).clamp(-6.,6.)
    torch.manual_seed(SEED)
    net=nn.Sequential(nn.Linear(X.shape[1],24),nn.SiLU(),nn.Linear(24,3))
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    opt=torch.optim.AdamW(net.parameters(),lr=.008,weight_decay=.025)
    data=[]
    for i in range(1,STEPS+1):
        w=net(X).softmax(1)
        risk=torch.einsum("bi,bij,bj->b",w,g,w)
        value=(risk*objective).sum()
        opt.zero_grad(set_to_none=True)
        value.backward()
        opt.step()
        data.append((i,float(value.detach()),*w.detach().mean(0).tolist()))
    pd.DataFrame(data,columns=("step","weighted_mse",*CANDIDATES)).to_csv(folder/"train.csv",index=False)
    torch.save(dict(state=net.state_dict(),mean=average,std=width),folder/"weights.pt")
    save(folder,mode=mode,steps=STEPS,parameters=sum(p.numel() for p in net.parameters()),
         new_native_denoises=0,new_confirmation_opened=0)
    return net.eval(),average,width


def weights_for(rows):
    cases=rows.groupby(["domain","file"]).file.transform("size")
    count=rows.groupby("domain").file.transform("nunique")
    unit=rows.groupby(["domain","file"]).baseline_risk.mean().groupby(level=0).mean()
    fixed=1/(cases*count*rows.domain.map(unit))
    assert np.isfinite(fixed).all()
    return torch.from_numpy((fixed/rows.domain.nunique()).to_numpy(dtype=np.float32))


@torch.inference_mode()
def measure(rows,truth,forecasts,features,base,models,folder):
    records=[]
    history=[]
    for k,name in enumerate(CANDIDATES):
        output_rows(records,rows,name,480,SEED,forecasts[:,k],truth,base)
    output_rows(records,rows,"fixed_blend",480,SEED,base,truth,base)
    output_rows(records,rows,"equal_three",480,SEED,forecasts.mean(1),truth,base)
    for mode,(m,mean,std) in models.items():
        coefficients=m(((features[mode]-mean)/std).clamp(-6.,6.)).softmax(1)
        pred=torch.einsum("bi,bicthw->bcthw",coefficients,forecasts)
        output_rows(records,rows,mode,480,SEED,pred,truth,base)
        history.append(rows[["domain","panel","file","origin","rate","fold","input_sha256"]].assign(
            arm=mode,**{k:coefficients[:,i].numpy() for i,k in enumerate(CANDIDATES)}))
    pd.concat(history,ignore_index=True).to_csv(folder/"weights_by_window.csv.gz",index=False,compression=GZIP)
    data=pd.DataFrame(records)
    data.to_csv(folder/"physical_leads.csv.gz",index=False,compression=GZIP)
    return data


def calibrate(folder,rows,raw,point,fit_ids,score_ids,score_book=None):
    fit_rows=rows.iloc[fit_ids]
    y=raw["y"][fit_ids]
    reference=.5*(raw["h"][fit_ids]+raw["n"][fit_ids])
    objective=weights_for(fit_rows.assign(baseline_risk=(reference-y).square().mean((1,2,3,4)).numpy()))
    train=point[0]
    train_features=representation(raw,fit_ids,train)
    cov=geometry(y,train)
    models={arm:fit(folder/arm,train_features[arm],cov,objective,arm) for arm in ARMS}
    if score_book is None:
        erows,eraw=rows,raw
    else:
        erows,eraw=score_book
    test=point[1]
    b=.5*(eraw["h"][score_ids]+eraw["n"][score_ids])
    vals=measure(erows.iloc[score_ids],eraw["y"][score_ids],test,
                 representation(eraw,score_ids,test),b,models,folder)
    return vals


def run_fold(parent,rows,raw,p,h,y,outer,stamp):
    gate=(outer+1)%4
    train=np.flatnonzero(~rows.fold.isin((gate,outer)))
    active=np.flatnonzero(rows.fold.eq(gate))
    held=np.flatnonzero(rows.fold.eq(outer))
    folder=parent/str(outer)
    folder.mkdir(exist_ok=True)
    schedule=draws(rows,train,SEED)
    w,risk=constants(rows,p,y,train)
    assert not np.isin(rows.fold.iloc[schedule.flatten()],(gate,outer)).any()
    pd.DataFrame(dict(step=np.repeat(np.arange(1,len(schedule)+1),8),source_index=schedule.flatten())).to_csv(
        folder/"draws.csv.gz",index=False,compression=GZIP)
    definition=folder/"definition.json"
    write(definition,dict(code=digest(Path(__file__)),protocol=digest(HERE/"RELIABILITY_PROTOCOL.md"),source=stamp,
                          source_fit_folds=sorted(set(rows.fold.iloc[train])),reliability_train_fold=gate,holdout_fold=outer,
                          held_originals=rows.iloc[held].file.nunique(),objective=risk,draw=digest(folder/"draws.csv.gz")))
    nested=(folder/"point_signed",folder/"point_history")
    for target,path in zip((p,h),nested):
        fit_one(path,target,y,w,schedule,"signed",SEED,digest(definition))
    values=[]
    for ids in (active,held):
        s= released(p,nested[0],ids)
        hist=released(h,nested[1],ids)
        values.append(predictors(raw,ids,hist,s))
    outcome=calibrate(folder,rows,raw,values,active,held)
    save(folder,definition=digest(definition),seed=SEED,updates=2*len(schedule)+len(ARMS)*STEPS,
         fits={x.name:digest(x/"receipt.json") for x in (*nested,*(folder/a for a in ARMS))},
         new_native_denoises=0,new_confirmation_opened=0)
    print(outer,"nested reliability complete",flush=True)
    return outcome


def deployment(rows,raw,p,h,stamp):
    fold=OUT/"deployment"
    fold.mkdir(exist_ok=True)
    er,ev,identity=load_issued("development")
    e_p,e_h=build(ev),history_batch(ev)
    source=torch.empty((len(rows),3,*raw["y"].shape[1:]),dtype=raw["y"].dtype)
    for j in range(4):
        ids=np.flatnonzero(rows.fold.eq(j))
        source[ids]=predictors(raw,ids,released(h,HISTORY/str(SEED)/str(j)/"fit",ids),
                                released(p,FIT/str(SEED)/str(j)/"signed",ids))
    ii=np.arange(len(er))
    emitted=predictors(ev,ii,released(e_h,HISTORY/str(SEED)/"deployment"/"fit",ii),
                       released(e_p,FIT/str(SEED)/"deployment"/"signed",ii))
    out=calibrate(fold,rows,raw,[source,emitted],np.arange(len(rows)),ii,(er,ev))
    save(fold,fit_source_stamp=stamp,development_stamp=identity,seed=SEED,updates=len(ARMS)*STEPS,
         fits={a:digest(fold/a/"receipt.json") for a in ARMS},new_native_denoises=0,new_confirmation_opened=0)
    return out


def score(root,points):
    f=file_view(points)
    f.to_csv(root/"file_metrics.csv.gz",index=False,compression=GZIP)
    f.groupby(["domain","panel","rate","arm"])[METRICS].mean().reset_index().to_csv(root/"absolute.csv",index=False)
    rng,exact,rows=np.random.default_rng(12451),{},[]
    labels=["domain","panel","rate"]
    for groups,q in f.groupby(labels):
        by={a:b.set_index("file").sort_index() for a,b in q.groupby("arm")}
        for candidate in ARMS:
            for ref in (*CANDIDATES,"fixed_blend","equal_three",*ARMS):
                if ref==candidate:
                    continue
                a,b=by[candidate],by[ref]
                assert a.index.equals(b.index)
                for m in ("mse","first","early5","late5","dynamic","lag1","lag4"):
                    p=pairs(a,b,m,rng)
                    n=len(a)
                    if groups[2]=="pooled" and 3<=n<=10:
                        if n not in exact:
                            exact[n]=bootstrap_draws(n)
                        p["group_lo"],p["group_hi"]=interval(a[m].to_numpy(),b[m].to_numpy(),*exact[n])
                    rows.append(dict(zip(labels,groups),arm=candidate,reference=ref,metric=m,**p))
    stat=pd.DataFrame(rows)
    stat.to_csv(root/"paired.csv",index=False)
    print(stat.query('arm=="signed_reliability" and rate=="pooled" and metric=="mse" and reference in ["signed","motion_reliability","learned_constant","history_signed","native_staged"]')[
          ["domain","panel","reference","effect_pct","group_lo","group_hi"]].round(4).to_string(index=False))
    save(root,seed=SEED,originals=f.file.nunique(),new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    setup()
    OUT.mkdir(exist_ok=True)
    rows,raw,stamp=load_issued("source")
    p,h=build(raw),history_batch(raw)
    y=raw["y"].cuda()
    source=OUT/"nested"
    source.mkdir(exist_ok=True)
    source_out=pd.concat([run_fold(source,rows,raw,p,h,y,j,stamp) for j in range(4)],ignore_index=True)
    dest=OUT/"source_score"
    dest.mkdir(exist_ok=True)
    score(dest,source_out)
    dev=deployment(rows,raw,p,h,stamp)
    dest=OUT/"development_score"
    dest.mkdir(exist_ok=True)
    score(dest,dev)
    save(OUT,code=digest(Path(__file__)),protocol=digest(HERE/"RELIABILITY_PROTOCOL.md"),seed=SEED,
         updates=4*(2*480+3*STEPS)+3*STEPS,nested={str(i):digest(source/str(i)/"receipt.json") for i in range(4)},
         source_score=digest(OUT/"source_score"/"receipt.json"),development_score=digest(dest/"receipt.json"),
         new_native_denoises=0,new_confirmation_opened=0)
