"""Train and free-run matched spatial corrections on real 20-frame issues."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from audit_coverage import write
from split_state_data import FROZEN, assemble
from compose_observation import OUT as PRIOR_SPLIT
from fit_anchor import OUT as OLDER_FIT, contexts_deploy, contexts_source
from fit_blend import SEEDS, STEPS, constants, draws
from fit_dynamic import setup
from fit_phase import GZIP, output_rows, save, trusted
from inspect_directions import split_action
from issue_anchor import data
from kinematics_data import digest
from split_field_net import ARMS, StateCorrector

HERE=Path(__file__).resolve().parent
OUT=HERE/"fit"
BASE="frozen_split"
STACK_FIELDS=("domain","panel","file","origin","rate","input_sha256")


def fit(p,truth,scale,schedule,path,arm,seed,definition,mode="natural",checkpoints=STEPS):
    if (path/"receipt.json").exists():
        recorded=trusted(path,"train.csv")
        assert recorded["definition"]==definition and recorded["steps"]==len(schedule),path
        return
    path.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(seed)
    net=StateCorrector().cuda()
    optimizer=torch.optim.AdamW(net.parameters(),lr=.0008,weight_decay=.001)
    log, trace=[],[]
    start=perf_counter()
    for t,k in enumerate(schedule,1):
        idx=torch.as_tensor(k,device=truth.device)
        y,d,z=net(p,idx,arm,mode)
        l=(truth[idx]-y).square().mean((1,3,4))
        loss=(l.mean(1)/scale[idx]).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(net.parameters(),.8)
        final=net.decoder[-1].weight.grad.norm()
        initial=net.observed[0].weight.grad.norm()
        query=net.encoder[0].weight.grad.norm()
        state=net.transition.weight.grad.norm()
        if t==1:
            assert torch.equal(y,p.centre[idx]) and final.item()>0.
        if t==2:
            assert min(query.item(),state.item(),initial.item())>0.
        optimizer.step()
        per_lead=z.detach().var(dim=(0,1,3,4),unbiased=False)
        trace.append(per_lead.cpu().tolist())
        vals=(loss,l.mean(),l[:,0].mean(),l[:,:5].mean(),l[:,-5:].mean(),
              d.square().mean(),per_lead.mean(),grad,final,initial,query,state)
        log.append([t,perf_counter()-start,*torch.stack(vals).detach().cpu().tolist()])
        if t in checkpoints:
            torch.save(net.state_dict(),path/f"step{t}.pt")
    metrics=["step","seconds","weighted_loss","mse","first","early5","late5","increment_energy",
             "state_variance","gradient","decoder_gradient","initial_gradient","query_gradient","state_gradient"]
    a=pd.DataFrame(log,columns=metrics)
    b=pd.DataFrame(trace,columns=[f"lead{i}" for i in range(1,21)]).assign(step=np.arange(1,len(trace)+1))
    assert np.isfinite(a.to_numpy()).all() and np.isfinite(b.to_numpy()).all()
    a.to_csv(path/"train.csv",index=False)
    b.to_csv(path/"state_leads.csv.gz",index=False,compression=GZIP)
    save(path,definition=definition,arm=arm,seed=seed,mode=mode,steps=len(schedule),
         parameters=sum(w.numel() for w in net.parameters()),new_native_denoises=0,new_confirmation_opened=0)


@torch.inference_mode()
def predict(p,arm,path,intervention="natural"):
    trusted(path.parent,path.name)
    net=StateCorrector().cuda().eval()
    net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    ids=torch.arange(len(p.centre),device=p.centre.device)
    a,b,c=zip(*(net(p,j,arm,intervention) for j in ids.split(16)))
    return torch.cat(a),torch.cat(b),torch.cat(c)


def approved_anchor(table,scope):
    folder=PRIOR_SPLIT/scope
    if not folder.is_dir():
        return None
    trusted(folder,"physical_leads.csv.gz")
    old=pd.read_csv(folder/"physical_leads.csv.gz")
    mask=old.arm.eq("norm_matched_observed_outside") & old.seed.eq(FROZEN)
    mask_new=table.arm.eq(BASE) & table.checkpoint.eq(480)
    keys=[*STACK_FIELDS,"lead"]
    # Each outer run contains a distinct subset of the one archived scope.
    paired=table.loc[mask_new,[*keys,"mse"]].merge(old.loc[mask,[*keys,"mse"]],on=keys,validate="one_to_one")
    assert len(paired)==int(mask_new.sum())
    np.testing.assert_allclose(paired.mse_x,paired.mse_y,rtol=1e-5,atol=2e-9)
    return dict(official_receipt=digest(folder/"receipt.json"),mse_max_delta=float((paired.mse_x-paired.mse_y).abs().max()))


def evaluate(meta,p,actual,seed,folder,scope,arms,identity,mode):
    folder.mkdir(exist_ok=True)
    values, actions, states=[],[],[]
    for stage in STEPS:
        output_rows(values,meta,BASE,stage,seed,p.centre.cpu(),actual.cpu(),p.centre.cpu())
        for arm in arms:
            v,d,z=predict(p,arm,folder.parent/arm/f"step{stage}.pt",mode)
            out=arm if mode=="natural" else f"{arm}_{mode}"
            output_rows(values,meta,out,stage,seed,v.cpu(),actual.cpu(),p.centre.cpu())
            terms=split_action(d,p.direction,actual-p.centre)
            action=meta[list(STACK_FIELDS)].assign(seed=seed,checkpoint=stage,arm=out,**terms)
            actions.append(action)
            zz=z.var(dim=(1,3,4),unbiased=False).cpu().numpy()
            energy=d.square().mean((1,3,4)).cpu().numpy()
            frame={f"lead{i+1}_state":zz[:,i] for i in range(20)}
            frame.update({f"lead{i+1}_energy":energy[:,i] for i in range(20)})
            states.append(meta[list(STACK_FIELDS)].assign(seed=seed,checkpoint=stage,arm=out,**frame))
    table=pd.DataFrame(values)
    baseline=approved_anchor(table,scope)
    table.to_csv(folder/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.concat(actions,ignore_index=True).to_csv(folder/"actions.csv.gz",index=False,compression=GZIP)
    pd.concat(states,ignore_index=True).to_csv(folder/"states.csv.gz",index=False,compression=GZIP)
    save(folder,identity=identity,seed=seed,scope=scope,formula_check=baseline,
         new_native_denoises=0,new_confirmation_opened=0)
    print(seed,folder.parent.name,scope,mode,"scored",len(meta),flush=True)


def prepare(rows,raw,stamp,fold):
    if fold=="deployment":
        book,source,views=contexts_deploy(rows,raw,stamp)
        allowed=np.arange(len(rows))
    else:
        book,source,views=contexts_source(rows,raw,stamp,fold)
        allowed=np.flatnonzero(rows.fold.ne(fold))
    p,pre=assemble(rows,raw,book,np.arange(len(rows)),stamp,fold,"source_balanced")
    truth=raw["y"].cuda()
    scale,risk=constants(rows,p,truth,allowed)
    return p,truth,scale,risk,allowed,views,dict(original_issuance=source,query_issuance=pre)


def run(rows,raw,stamp,seed,fold,arms):
    p,y,w,risk,allowed,views,parents=prepare(rows,raw,stamp,fold)
    schedule=draws(rows,allowed,seed)
    prior=OLDER_FIT/str(seed)/str(fold)
    trusted(prior,"draws.csv.gz")
    assert np.array_equal(schedule,pd.read_csv(prior/"draws.csv.gz").source_index.to_numpy().reshape(-1,8))
    assert not rows.fold.iloc[schedule.ravel()].eq(fold).any()
    path=OUT/str(seed)/str(fold)
    path.mkdir(exist_ok=True,parents=True)
    spec=path/"definition.json"
    write(spec,dict(code=digest(Path(__file__)),model=digest(HERE/"split_field_net.py"),issue=digest(HERE/"split_state_data.py"),
                    protocol=digest(HERE/"PROTOCOL.md"),prior=parents,seed=seed,fit_scope=fold,source=stamp,
                    original_schedule=digest(prior/"draws.csv.gz"),loss_scale=risk,frozen_seed=FROZEN,
                    updates=len(schedule),physical_prediction_frames=20))
    for a in arms:
        fit(p,y,w,schedule,path/a,a,seed,digest(spec))
        print(seed,fold,a,"fitted",flush=True)
    for scope,r,x,b,idx,link in views:
        source_stamp=stamp if scope.startswith("source") else data(scope)[2]
        pp,more=assemble(r,x,b,idx,source_stamp,fold,scope)
        evaluate(r.iloc[idx],pp,x["y"][idx].cuda(),seed,path/scope,scope,arms,dict(upstream=link,queries=more),"natural")
    save(path,fit=digest(spec),arms={a:digest(path/a/"receipt.json") for a in arms},
         seed=seed,fold=fold,updates=len(schedule)*len(arms),new_native_denoises=0,new_confirmation_opened=0)


def preflight(rows,raw,stamp):
    p,truth,scale,_,allowed,_,_=prepare(rows,raw,stamp,0)
    schedule=draws(rows,allowed,42)[:12]
    folder=HERE/"preflight"
    folder.mkdir(exist_ok=True)
    for a in ARMS:
        fit(p,truth,scale,schedule,folder/a,a,42,digest(Path(__file__)),checkpoints=(12,))
        print(a,"zero output and spatial gradients verified on registered examples",flush=True)
    save(folder,real_optimization_steps=12*len(ARMS),source_identity=stamp,new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds",type=int,choices=SEEDS,nargs="+",default=[42])
    parser.add_argument("--folds",type=int,choices=range(4),nargs="+",default=list(range(4)))
    parser.add_argument("--arms",choices=ARMS,nargs="+",default=list(ARMS))
    parser.add_argument("--deploy",action="store_true")
    parser.add_argument("--preflight",action="store_true")
    opt=parser.parse_args()
    setup()
    rows,raw,stamp=data("source")
    if opt.preflight:
        preflight(rows,raw,stamp)
    for seed in opt.seeds:
        for tag in ("deployment",) if opt.deploy else opt.folds:
            run(rows,raw,stamp,seed,tag,tuple(dict.fromkeys(opt.arms)))
