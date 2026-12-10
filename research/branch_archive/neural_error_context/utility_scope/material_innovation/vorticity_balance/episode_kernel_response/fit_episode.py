"""Run true 20-frame residual episodes with the same frozen anchor at fitting and validation."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from acquire_poitiers import sha_file,write
from data_band import MatchedWindows
from episode_data import Support
from episode_model import ARMS,Response,build_inputs,matched_mismatch,stack,support_issue
from fit_complement import predict as predict_fine
from fit_complement_native import lawful
from fit_direction_readout import CLOCK,FINE,sources
from fit_hidden import signed_rows
from regime_data import HISTORY
from fit_horizon_state import save_receipt,verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_nested_ensemble import freeze_experts
from fit_patch import build_frozen,clocks
from hidden_cache import HiddenArchive,RECORD,tensor_keys
from learn_observed_motion import OUT as WARP,load as load_warp
from medium_matching import matched_ids,ordered_draws
from prepare_prefix_direction import BANK
from ridge_data import FOLDS
from run_innovations import read_json
from score_components import checked
from score_external import GZIP
from train_prefix import configure

ROOT=Path(__file__).resolve().parent
FITS=ROOT/"fits"
ROLES=("mixed","measured")
STEPS=(240,480,960)


@torch.no_grad()
def assemble(panel,ids,history,strategy,proxy,warp):
    x,r=clocks(panel,ids)
    point=strategy(panel,ids)
    raw=panel.data["refs"]
    clean,_=history.lookup(x)
    return build_inputs(x,r,point,raw["native"][ids],raw[HISTORY][ids],clean,proxy,warp)


def strategy(scope,fold,seed,cutoff):
    fine,aux=build_frozen(fold,cutoff,seed)
    helper=Support()
    if scope=="mixed":
        def anchor(panel,ids):
            a=lawful(panel,cutoff,helper,"complement_native")
            return panel.base()[ids]+predict_fine(fine,tuple(t[ids] for t in a),"high_history").to(panel.direct)
        return anchor,aux
    expert,scale,_,_=sources(seed,fold,"measured")
    archive=HiddenArchive()
    def anchor(panel,ids):
        part=None if isinstance(ids,slice) else ids
        z=freeze_experts(panel,archive,[(expert,scale)],part)
        return panel.base()[ids]+z[:,0]+z[:,1]
    return anchor,aux


@torch.inference_mode()
def infer(model,episode,arm):
    return torch.cat([model(*episode.view(i,arm))[0] for i in torch.arange(len(episode)).split(8)])


def load(folder,step):
    name=f"step{step}.pt"
    assert sha_file(folder/name)==read_json(folder/"receipt.json")["products"][name]
    model=Response().cuda().eval()
    model.load_state_dict(torch.load(folder/name,map_location="cpu",weights_only=True))
    return model


def fit(folder,source,truth,order,hold,arm,seed,definition,smoke):
    if not smoke and (folder/"receipt.json").exists():
        assert verify(folder)["definition"]==definition and read_json(folder/"order.json")==order
        return
    torch.manual_seed(seed)
    model=Response().cuda()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.00065,weight_decay=.001)
    start=perf_counter()
    train,valid=[],[]
    for step,ids in enumerate(order,1):
        d,adaptive,beta=model(*source.view(ids,arm))
        point=source.anchor[ids]+d
        risk=(point-truth[ids]).square()
        optimizer.zero_grad(set_to_none=True)
        (risk.mean()/(.1**2)).backward()
        g=nn.utils.clip_grad_norm_(model.parameters(),.8)
        enc=model.basis.weight.grad.norm()
        query=model.query.weight.grad.norm()
        past=model.observed[0].weight.grad.norm()
        damp=model.log_damping.grad
        if step==1:
            assert torch.equal(point,source.anchor[ids]) and model.decoder[-1].weight.grad.norm()>0
        if step==2:
            assert enc>0 and query>0 and past>0
            if arm!="ridge_detached":
                assert damp is not None and damp.abs()>0
        optimizer.step()
        metrics=(risk.mean(),risk[:,:,:1].mean(),risk[:,:,:5].mean(),risk[:,:,-5:].mean(),
                 d.square().mean(),adaptive.square().mean(),beta.square().mean(),g,enc,query,past)
        train.append([step,*torch.stack(metrics).detach().cpu().tolist(),None if damp is None else damp.item()])
        if not smoke and step in STEPS:
            torch.save(model.state_dict(),folder/f"step{step}.pt")
        if not smoke and step in (120,240,480,720,960):
            for p,u in hold:
                a=infer(model,u,arm)
                mse=(u.anchor+a-p.data["y"]).square().mean((1,3,4)).cpu().numpy()
                z=pd.DataFrame(mse).groupby(p.data["rows"].file.to_numpy()).mean().mean()
                valid.append([step,p.scope,z.mean(),z.iloc[0],z.iloc[:5].mean(),z.iloc[-5:].mean()])
    assert np.isfinite(np.array([row[:-1] for row in train])).all()
    if not smoke:
        channels=["step","mse","first","early5","late5","energy","adaptive_energy","coefficient_energy","gradient",
                  "basis_gradient","query_gradient","passive_gradient","damping_gradient"]
        pd.DataFrame(train,columns=channels).to_csv(folder/"train.csv",index=False)
        pd.DataFrame(valid,columns=["step","scope","mse","first","early5","late5"]).to_csv(folder/"validation.csv",index=False)
        write(folder/"order.json",order)
        save_receipt(folder,"receipt.json",definition=definition,updates=len(order),seconds=perf_counter()-start,
                     parameters=sum(p.numel() for p in model.parameters()),new_native_denoises=0,new_confirmation_opened=0)


@torch.inference_mode()
def observed_validation(model,u,metadata,scope,fold,seed,arm):
    risks=[]; errors=[]
    for ids in torch.arange(len(u)).split(8):
        e,b=model.support_validation(u.history_features[ids],u.outcomes[ids])
        risks.append(e.square().mean((1,3,4)).cpu())
        errors.append(b.square().mean((1,3,4)).cpu())
    joined=torch.cat(risks).tolist()
    original=torch.cat(errors).tolist()
    rows=[]
    for r,post,prior in zip(metadata,joined,original):
        for j,(mse,base) in enumerate(zip(post,prior),1):
            rows.append(dict(**r,scope=scope,fold=fold,seed=seed,arm=arm,cut=8,lead=j,
                             dt_seconds=.04*j,adapted_mse=mse,base_mse=base))
    return rows


def vocabulary(seed,f,kind):
    if kind=="prefix":
        return None
    folder=WARP/str(seed)/str(f)
    assert sha_file(folder/"receipt.json")==read_json(folder.parent/"receipt.json")["folds"][str(f)]
    return load_warp(folder)


def run(seed,role,steps,arms,kind,smoke):
    torch.backends.cuda.matmul.allow_tf32=False
    data,history=MatchedWindows(),HiddenArchive()
    out=FITS/f"{role}_{kind}_{seed}_{steps}"
    identity=dict(code={p:sha_file(ROOT/p) for p in ("fit_episode.py","episode_model.py","PROTOCOL.md")},
                  source=data.provenance,single_trajectory=sha_file(RECORD/"receipt.json"),seed=seed,role=role,
                  anchor=sha_file((FINE if role=="mixed" else CLOCK/f"measured_{seed}")/"receipt.json"),
                  proxy=sha_file((BANK if kind=="prefix" else WARP)/str(seed)/"receipt.json"),
                  steps=steps,arms=list(arms),training_anchor_is_deployed_anchor=True)
    rule=out/"definition.json"
    if not smoke:
        out.mkdir(exist_ok=True,parents=True)
        if not rule.exists():
            write(rule,identity)
        assert read_json(rule)==identity
    future,utility,short,proof,coverage=[],[],[],{},[]
    for f,_ in enumerate(FOLDS):
        a,b,panels,matching,_,cutoff,*_=data.fold(f)
        n=len(a.data["rows"])
        selected=matched_ids(matching,n)
        pairs=((a,selected["measured"]),(b,[i-n for i in selected["numerical"]]))
        desired=pairs if role=="mixed" else pairs[:1]
        anchor,proxy=strategy(role,f,seed,cutoff)
        warp=vocabulary(seed,f,kind)
        x=[assemble(p,v,history,anchor,proxy,warp) for p,v in desired]
        source=stack(*x) if len(x)==2 else x[0]
        y=torch.cat([p.data["y"][v] for p,v in desired])
        train_hash={q for p,v in desired for q in tensor_keys(p.data["x"][v])}
        by_id={u:i for i,u in enumerate(selected[role])}
        drawn=[[by_id[v] for v in line] for line in ordered_draws(matching,n,steps,seed+f)[role]]
        if smoke:
            small,r=clocks(a,selected["measured"][:4])
            altered=small.clone()
            altered[r==1,:,-4:] += .056
            altered[r==2,:,-2:] += .056
            s,t=support_issue(small,r,proxy,warp)
            new,e=support_issue(altered,r,proxy,warp)
            # In both clocks the first two cutoffs are unaffected by the latest observations.
            assert torch.equal(new[:,:,:4],s[:,:,:4]) and torch.equal(e[:,:,:4],t[:,:,:4])
            assert not torch.equal(e[:,:,4:],t[:,:,4:])
            torch.testing.assert_close(matched_mismatch(t).norm(dim=1),t.norm(dim=1),rtol=2e-6,atol=2e-7)
            for arm in arms:
                fit(out,source,y,drawn[:4],[],arm,seed,None,True)
            print("strict observed examples, actual patch solve and gradients",f,role,kind,flush=True)
            return
        hold=[]
        for p in panels:
            assert train_hash.isdisjoint(tensor_keys(p.data["x"]))
            u=assemble(p,slice(None),history,anchor,proxy,warp)
            hold.append((p,u))
            records(future,p,f,"episode_anchor",0,seed,u.anchor.cpu())
        coverage.append(dict(fold=f,source_windows=len(source),unique_observed=len(train_hash),
                             target_windows=sum(len(z) for _,z in hold),role=role))
        for arm in arms:
            loc=out/f"{f}/{arm}"
            loc.mkdir(exist_ok=True,parents=True)
            fit(loc,source,y,drawn,hold,arm,seed,sha_file(rule),False)
            proof[f"{f}/{arm}"]=sha_file(loc/"receipt.json")
            for step in [s for s in STEPS if s<=steps]:
                model=load(loc,step)
                for p,u in hold:
                    d=infer(model,u,arm).cpu()
                    point=u.anchor.cpu()+d
                    records(future,p,f,arm,step,seed,point)
                    signed_rows(utility,p,arm,role,f,seed,step,point,d)
                    if step==steps:
                        m=p.data["rows"][["file","group","rate","boundary"]].to_dict("records")
                        short.extend(observed_validation(model,u,m,p.scope,f,seed,arm))
            print("closed-form observed-suffix episode",role,kind,seed,f,arm,flush=True)
    data=with_columns(pd.DataFrame(future))
    key=["scope","file","rate","boundary","lead"]
    keys=[*key,"checkpoint","arm","seed"]
    assert not data.duplicated(keys).any() and data.groupby([c for c in keys if c!="lead"]).lead.nunique().eq(20).all()
    if role=="measured":
        ref=checked(CLOCK/f"measured_{seed}","physical_leads.csv.gz").query("arm=='clock_matched' and checkpoint==960")
        found=data[data.arm.eq("episode_anchor")][key+["mse"]].merge(ref[key+["mse"]],on=key,validate="one_to_one")
        assert len(found)==len(ref) and (found.mse_x-found.mse_y).abs().max()<2e-8
    data.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(utility).to_csv(out/"signed_utility.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(short).to_csv(out/"observed_leaveout.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(coverage).to_csv(out/"coverage.csv",index=False)
    save_receipt(out,"receipt.json",definition=sha_file(rule),fits=proof,updates=len(proof)*steps,
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--role",choices=ROLES,default="mixed")
    cli.add_argument("--proxy",choices=("prefix","warp"),default="prefix")
    cli.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    cli.add_argument("--steps",type=int,choices=STEPS,default=480)
    cli.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    cli.add_argument("--smoke",action="store_true")
    a=cli.parse_args()
    configure()
    run(a.seed,a.role,a.steps,a.arms,a.proxy,a.smoke)
