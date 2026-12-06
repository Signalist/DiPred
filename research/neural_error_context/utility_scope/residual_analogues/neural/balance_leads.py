"""Test whether training-only lead weights recover early residual accuracy."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analyze_alignment import paired
from error_transition_clock import align
from fit_material import banks, set_device
from kinematics_data import digest
from residual_neural import (ARMS, HERE, OUT, STRONG, Corrector, assemble, batches, context, evaluate,
                             frame_context, report, slice_fields)


def risks(p,y,index):
    v=(p-y).square().mean((1,3,4)).cpu().numpy()
    columns=list(range(1,21))
    score=pd.DataFrame(v,columns=columns).assign(rate=index.rate.to_numpy(),file=index.file.to_numpy())
    file=score.groupby(["rate","file"])[columns].mean()
    return file.groupby(level="rate").mean()


def continue_fit(arm, data, center, truth, index, weights, scales, order, initial, out):
    model=Corrector().cuda()
    model.load_state_dict(torch.load(initial,map_location="cpu",weights_only=True))
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.0005)
    trace=[]
    raw=hashlib.sha256()
    for step,ix in enumerate(order,361):
        raw.update(ix.astype(np.int64).tobytes())
        delta,state=model(*slice_fields(data,ix),arm)
        loss=(center[ix]+delta-truth[ix]).square().mean((1,3,4))
        objective=(loss*weights[ix]/scales[ix,None]).mean()
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        whole=torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
        internal=model.state.weight_hh.grad.norm()
        optimizer.step()
        with torch.no_grad():
            stats=torch.stack((objective,whole,internal,state.var(dim=1).mean(),delta.square().mean(),
                               loss.mean(),loss[:,0].mean(),loss[:,:5].mean(),loss[:,-5:].mean())).cpu().tolist()
        assert np.isfinite(stats).all()
        trace.append((step,*stats))
    file=out/f"{arm}_720.pt"
    torch.save(model.state_dict(),file)
    cols=("update","objective","gradient","state_gradient","state_time_variance","update_energy","mse","first","early5","late5")
    pd.DataFrame(trace,columns=cols).to_csv(out/f"{arm}_training.csv",index=False)
    return dict(weight=digest(file),initial=digest(initial),same_updates_sha256=raw.hexdigest(),
                updates=len(order),presentations=sum(len(b) for b in order))


def real_clock(index, fields):
    match=index.domain.eq("numerical_controlled_cylinder").to_numpy()
    controlled=index[match].reset_index(drop=True)
    inputs={k:fields[k][match] for k in ("x","y")}
    a,b,true=align(controlled,inputs)
    left=a["index"].to_numpy()
    right=b["index"].to_numpy()
    assert torch.equal(inputs["y"][left,:,1::2],inputs["y"][right,:,:10])
    return a,b


def compare(frame,out,clocks):
    key=["panel","domain","stratum","rate","checkpoint","role","file","arm","objective"]
    point=frame.assign(first=frame.mse.where(frame.lead.eq(1)),early5=frame.mse.where(frame.lead.le(5)),
                       late5=frame.mse.where(frame.lead.ge(16)))
    columns=["mse","dynamic","mean_field","lag1","lag4","first","early5","late5","fluctuation"]
    f=point.groupby(key)[columns].mean().reset_index()
    results=[]
    dims=key[:4]
    for identity,g in f.groupby(dims):
        for arm in ARMS:
            use=g[g.arm.eq(arm)]
            for metric in columns:
                ans=paired(use,metric,"objective","balanced","plain")
                results.append(dict(zip(dims,identity),arm=arm,metric=metric,**ans))
    pd.DataFrame(results).to_csv(out/"matched_objective.csv",index=False)
    a,b=clocks
    join=["role","domain","file","member","origin","rate","boundary"]
    keys=pd.concat((a[join],b[join]),ignore_index=True).drop_duplicates()
    same=point.merge(keys,on=join,how="inner",validate="many_to_one")
    same=same[(same.rate.eq(1)&same.lead.mod(2).eq(0))|(same.rate.eq(2)&same.lead.le(10))].copy()
    same["lead_common_clock"]=np.where(same.rate.eq(1),same.lead//2,same.lead)
    assert len(same)==len(keys)*10*point.arm.nunique()*point.objective.nunique()
    same.to_csv(out/"exact_common_time.csv.gz",index=False)
    risk=same.groupby(["role","domain","file","rate","arm","objective"]).mse.mean().reset_index()
    s=[]
    for (objective,rate),g in risk.groupby(["objective","rate"]):
        for ref in (STRONG,"native_parallel","displaced_recurrent","history_recurrent"):
            est=paired(g[g.arm.isin(("native_recurrent",ref))],"mse","arm","native_recurrent",ref)
            s.append(dict(objective=objective,rate=rate,reference=ref,**est))
    pd.DataFrame(s).to_csv(out/"exact_common_time_pairs.csv",index=False)


def main():
    set_device()
    out=HERE/"lead_balance"
    out.mkdir(exist_ok=True)
    seed=42
    base=OUT/str(seed)
    reference=json.loads((base/"receipt.json").read_text())
    data,index,_=banks()
    (f,fi),(h,hi)=assemble(data,index)
    cl=real_clock(hi,h)
    ff=context(f)
    hh=context(h)
    fit={k:frame_context(f,k,ff) for k in ARMS}
    held={k:frame_context(h,k,hh) for k in ARMS}
    fit_risk=risks(f[STRONG],f["y"],fi)
    balanced=fit_risk.clip(lower=1e-9).pow(-.5)
    balanced=balanced.div(balanced.mean(axis=1),axis=0)
    balanced.to_csv(out/"weights_by_rate_and_lead.csv")
    scale_data=fit_risk.mean(1).reindex(fi.rate)
    scale=torch.as_tensor(scale_data.to_numpy(),device="cuda",dtype=torch.float32)
    w=torch.as_tensor(balanced.reindex(fi.rate).to_numpy(),device="cuda",dtype=torch.float32)
    order=batches(fi,720,seed)[360:]
    checked={}
    all_rows=[]
    for name,weight in (("plain",torch.ones_like(w)),("balanced",w)):
        loc=out/name
        loc.mkdir(exist_ok=True)
        checked[name]={}
        for arm in ARMS:
            original=base/f"{arm}_360.pt"
            assert digest(original)==reference["weights"][arm]["weights"]["360"]
            checked[name][arm]=continue_fit(arm,fit[arm],f[STRONG],f["y"],fi,weight,scale,order,original,loc)
        raw=evaluate(loc,ARMS,hi,h,held,(720,))
        report(loc,raw)
        all_rows.append(raw.assign(objective=name))
        print(name,len(raw),"actual lead rows",flush=True)
    compare(pd.concat(all_rows,ignore_index=True),out,cl)
    stamp=dict(code=digest(Path(__file__)),source_checkpoint_receipt=digest(base/"receipt.json"),
               weights=checked,train_files=fi.file.nunique(),test_windows=len(hi),
               total_actual_physical_leads=sum(map(len,all_rows)),same_physical_cylinder_targets=len(cl[0])*10,
               no_new_native_calls=True,confirmation_opened=0)
    (out/"receipt.json").write_text(json.dumps(stamp,indent=2)+"\n")


if __name__=="__main__":
    main()
