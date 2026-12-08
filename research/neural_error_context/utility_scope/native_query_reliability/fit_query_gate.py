"""Train matched legal query reliability controls on real, grouped source folds."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from audit_coverage import write
from fit_additive_history_query import measured
from fit_blend import SEEDS,draws
from fit_conditional_writes import OUT as ADDITIVE
from fit_dynamic import setup
from fit_mixed_piv import OUT as MIXED,STEPS,base_meta,dosage,subset,union,weights
from fit_phase import GZIP,output_rows,save,trusted
from fit_split_state import BASE,prepare
from issue_anchor import data
from kinematics_data import digest
from piv_bridge import CACHE,OUT as BRIDGE,SPLITS,loaded_bridge
from split_state_data import assemble

from query_gate import ARMS,QueryGate,candidates,requery

HERE=Path(__file__).resolve().parent
OUT=HERE/"fits"


def train(pack,y,w,schedule,path,arm,seed,identity):
    if (path/"receipt.json").is_file():
        assert trusted(path,"train.csv")["definition"]==identity
        return
    path.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(seed)
    net=QueryGate(arm).cuda()
    count=sum(v.numel() for v in net.parameters())
    expected={"half_query":19616,"scalar_query":19622}
    assert count==expected.get(arm,19761)
    optimizer=torch.optim.AdamW(net.parameters(),lr=.0008,weight_decay=.001)
    start,rows=perf_counter(),[]
    router_params=list(net.router.parameters()) if hasattr(net,"router") else []
    for t,k in enumerate(schedule,1):
        ids=torch.as_tensor(k,device=y.device)
        pred,d,state,gate=net(pack,ids)
        loss_lead=(y[ids]-pred).square().mean((1,3,4))
        loss=(loss_lead.mean(1)/w[ids]).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(net.parameters(),.8)
        grad_router=torch.stack([v.grad.square().sum() for v in router_params]).sum().sqrt() if router_params else loss.new_zeros(())
        rd=net.corrector.decoder[-1].weight.grad.norm()
        if t==1:
            assert torch.equal(pred,pack.centre[ids]) and rd.item()>0
            assert torch.equal(gate,torch.full_like(gate,.5))
        if t==2 and router_params:
            assert float(grad_router)>0
        optimizer.step()
        stats=(loss,loss_lead.mean(),loss_lead[:,0].mean(),loss_lead[:,-5:].mean(),d.square().mean(),
               state.var(unbiased=False),grad,grad_router,rd,gate.mean(),gate.std(unbiased=False),
               gate.mean((3,4)).std(dim=2,unbiased=False).mean(),gate.std((3,4),unbiased=False).mean())
        rows.append([t,perf_counter()-start,*torch.stack(stats).detach().cpu().tolist()])
        if t in STEPS:
            torch.save(net.state_dict(),path/f"step{t}.pt")
    columns=("step","seconds","loss","mse","first_frame","last5_mse","correction_energy","state_variance",
             "gradient","router_gradient","decoder_gradient","gate_mean","gate_std","temporal_gate_std","local_gate_std")
    log=pd.DataFrame(rows,columns=columns)
    assert np.isfinite(log.to_numpy()).all()
    log.to_csv(path/"train.csv",index=False)
    save(path,definition=identity,seed=seed,arm=arm,updates=len(schedule),parameters=count,
         new_native_denoises=0,new_confirmation_opened=0)


@torch.inference_mode()
def forecast(p,arm,path):
    trusted(path.parent,path.name)
    net=QueryGate(arm).cuda().eval()
    net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    ids=torch.arange(len(p.centre),device=p.centre.device)
    return tuple(torch.cat(v) for v in zip(*(net(p,j) for j in ids.split(16))))


def record(home,scope,meta,p,y,seed,arms):
    results,routes=[],[]
    centre,y=p.centre.cpu(),y.cpu()
    for step in STEPS:
        output_rows(results,meta,BASE,step,seed,centre,y,centre)
        for arm in arms:
            field,_,_,gate=forecast(p,arm,home/arm/f"step{step}.pt")
            output_rows(results,meta,arm,step,seed,field.cpu(),y,centre)
            g=gate.mean((1,3,4)).cpu().numpy()
            var=gate.std((1,3,4),unbiased=False).cpu().numpy()
            key=["domain","panel","file","origin","rate","input_sha256"]
            for j in range(20):
                routes.append(meta[key].assign(arm=arm,seed=seed,step=step,lead=j+1,
                                               native_query_weight=g[:,j],native_query_spatial_std=var[:,j]))
    path=home/scope
    path.mkdir(exist_ok=True)
    raw=pd.DataFrame(results)
    key=["input_sha256","arm","checkpoint"]
    assert raw.groupby(key).lead.nunique().eq(20).all() and not raw.duplicated([*key,"lead"]).any()
    raw.to_csv(path/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.concat(routes,ignore_index=True).to_csv(path/"routes.csv.gz",index=False,compression=GZIP)
    save(path,scope=scope,windows=len(meta),new_native_denoises=0,new_confirmation_opened=0)
    print(seed,home.name,scope,"scored",len(meta),flush=True)


@torch.inference_mode()
def unit_check(p):
    idx=torch.arange(8,device=p.centre.device)
    n,h,v,q=candidates(p,idx)
    torch.testing.assert_close(n[:,:10],h[:,:10],atol=0,rtol=0)
    for w,endpoint in ((1,n),(0,h)):
        value=requery(n,v,q,torch.full_like(v[:,:1],w))
        torch.testing.assert_close(value,endpoint,atol=4e-6,rtol=2e-5)
    torch.manual_seed(19013)
    w=torch.rand_like(v[:,:1])
    d=requery(n,v,q,w)[:,10:12].sinh()
    desired=torch.lerp(q.square(),v.square(),w).sum((1,3,4))
    torch.testing.assert_close(d.square().sum((1,3,4)),desired,atol=2e-6,rtol=2e-5)


def run(rows,raw,stamp,fold,seed,arms,archive):
    parent=MIXED/str(seed)/str(fold)
    old=json.loads((parent/"definition.json").read_text())
    trusted(parent,"substitutions.csv.gz")
    p,y,w,risk,keep,views,original=prepare(rows,raw,stamp,fold)
    mr,mp,my,_,rec=loaded_bridge(fold)
    mp,source_history=measured(mp,archive,fold,rows)
    excluded=() if fold=="deployment" else SPLITS[fold]
    allowed=np.flatnonzero(mr.panel.eq("source_new")&~mr.group.isin(excluded))
    joint=np.concatenate([draws(rows,keep,k) for k in (seed,seed+159,seed+160)])
    order,actual=dosage(rows,mr,allowed,joint,seed)
    chk=pd.read_csv(parent/"substitutions.csv.gz")
    assert np.array_equal(actual,chk[["measured_i","measured_j"]].to_numpy())
    assert np.array_equal(joint[:,:2],chk[["numeric_i","numeric_j"]].to_numpy())
    mw,mrisk=weights(mr,mp,my,allowed)
    assert dict(numeric=risk,measured=mrisk)==old["norms"]
    complete,obs,scales=union(p,mp),torch.cat((y,my)),torch.cat((w,mw))
    unit_check(complete)
    path=OUT/str(seed)/str(fold)
    path.mkdir(exist_ok=True,parents=True)
    spec=path/"definition.json"
    write(spec,dict(code=digest(Path(__file__)),model=digest(HERE/"query_gate.py"),source=stamp,
                    protocol=digest(HERE/"PROTOCOL.md"),original=original,measured=rec,history=source_history,
                    parent=digest(parent/"receipt.json"),seed=seed,fold=fold,arms=list(arms),
                    schedule=digest(parent/"substitutions.csv.gz")))
    for arm in arms:
        train(complete,obs,scales,order["full"],path/arm,arm,seed,digest(spec))
        print(seed,fold,arm,"trained",flush=True)
    del complete,obs,scales
    for scope,r,q,a,j,_ in views:
        if scope=="source_balanced":
            continue
        seal=stamp if scope.startswith("source") else data(scope)[2]
        current,_=assemble(r,q,a,j,seal,fold,scope)
        record(path,scope,r.iloc[j],current,q["y"][j],seed,arms)
    if fold!="deployment":
        label="measured_expanded" if fold==3 else "measured_original"
        ids=np.flatnonzero(mr.panel.eq(label)&mr.group.isin(excluded))
        record(path,label,base_meta(mr.iloc[ids]),subset(mp,ids),my[ids],seed,arms)
    save(path,definition=digest(spec),updates=len(joint)*len(arms),new_native_denoises=0,
         new_confirmation_opened=0,energy_and_endpoint_checks=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds",type=int,nargs="+",default=list(range(4)),choices=range(4))
    parser.add_argument("--seed",type=int,choices=SEEDS,default=42)
    parser.add_argument("--arms",nargs="+",choices=ARMS,default=list(ARMS))
    parser.add_argument("--deploy",action="store_true")
    opts=parser.parse_args()
    setup()
    rows,raw,stamp=data("source")
    reg=trusted(BRIDGE,"roster.csv.gz")
    src=CACHE/reg["cache"]
    assert digest(src)==reg["cache_sha256"]
    held=torch.load(src,map_location="cpu",weights_only=True)
    for fold in ("deployment",) if opts.deploy else opts.folds:
        run(rows,raw,stamp,fold,opts.seed,tuple(dict.fromkeys(opts.arms)),held)
