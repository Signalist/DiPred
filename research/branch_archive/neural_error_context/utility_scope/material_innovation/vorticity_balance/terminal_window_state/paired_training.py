"""Train a single-window terminal readout with matching original/time contrasts."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from acquire_poitiers import sha_file,write
from audit_window import scale
from crosslead_hidden import HiddenCrosslead
from data_band import MatchedWindows
from fit_band_state import STEPS,VALIDATION
from fit_hidden import load,prediction,read_fields,signed_rows
from fit_horizon_state import save_receipt,verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from hidden_cache import HiddenArchive,RECORD
from medium_matching import matched_ids
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from terminal_inputs import packets,terminal

ROOT=Path(__file__).resolve().parent
ARMS=("paired_ordinary","paired_same_original","paired_other_original")
ROLES=("mixed","measured")


def batch_schedule(measured,numerical,matching,active,role,n_updates,seed):
    rng=np.random.default_rng(seed)
    rows=(measured.data["rows"].reset_index(drop=True),numerical.data["rows"].reset_index(drop=True))
    shift=len(rows[0])
    maps={old:new for new,old in enumerate(active)}
    slots={}
    for identity,cases in matching.items():
        permits={}
        for medium in (0,1):
            for clock in (0,1):
                chosen=[r[medium][clock] for r in cases]
                good=[(u,v) for j,u in enumerate(chosen) for v in chosen[j+1:]
                      if abs(rows[medium].iloc[u].boundary-rows[medium].iloc[v].boundary)>=40*(clock+1)]
                # Each paired contrast compares nonoverlapping observed and forecast supports.
                if good:
                    permits[medium,clock]=good
        needed={(0,0),(0,1)} if role=="measured" else {(0,0),(0,1),(1,0),(1,1)}
        if set(permits)>=needed:
            slots[identity]=permits
    assert len(slots)>=4
    result=[]
    for step in range(n_updates):
        choices=rng.choice(sorted(slots),4,replace=False)
        clock=step%2
        groups=((0,0),(0,0),(0,1),(0,1)) if role=="measured" else ((0,clock),(0,clock),(1,1-clock),(1,1-clock))
        entries=[]
        for p,(medium,rate) in zip(choices,groups):
            m=slots[p][medium,rate]
            u,v=m[rng.integers(len(m))]
            if rng.integers(2):
                u,v=v,u
            a,b=(rows[medium].iloc[i] for i in (u,v))
            assert a.file==b.file and a.rate==b.rate==rate+1
            assert abs(a.boundary-b.boundary)>=40*(rate+1)
            entries.append([maps[i+medium*shift] for i in (u,v)])
        flat=[i for pair in entries for i in pair]
        assert len(set(flat))==8
        result.append(entries)
    return result,len(slots)


def current_fields(panel,archive,inds,scales):
    q,z=packets(read_fields(panel,archive,inds),scales)
    return q,terminal(z)


def contrast_loss(error, arm):
    errors=error.unflatten(0,(4,2))
    left=errors[:,0]
    right=errors[:,1]
    if arm=="paired_other_original":
        right=right[[1,0,3,2]]
    b=((left+right)*.5).square().mean()
    w=((left-right)*.5).square().mean()
    loss=(b+w) if arm=="paired_ordinary" else .5*b+1.5*w
    return loss,b,w


def fit(path,arm,features,base,y,ordered,seed,definition,evals):
    if (path/"receipt.json").exists():
        note=verify(path)
        assert note["definition"]==definition and read_json(path/"order.json")==ordered
        return
    torch.manual_seed(seed)
    model=HiddenCrosslead().cuda()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.00065,weight_decay=.001)
    trace,hold=[],[]
    start=perf_counter()
    for step,rows in enumerate(ordered,1):
        batch=[i for pair in rows for i in pair]
        d,state,branch=model(*(x[batch] for x in features))
        result=base[batch]+d
        error=result-y[batch]
        raw=error.square()
        cost,offset,difference=contrast_loss(error,arm)
        if step in (1,2,480,960):
            torch.testing.assert_close(raw.mean(),offset+difference,rtol=1e-6,atol=1e-8)
            assert torch.equal(result[:,:,0],base[batch,:,0])
        optimizer.zero_grad(set_to_none=True)
        (cost/(.10**2)).backward()
        norm=nn.utils.clip_grad_norm_(model.parameters(),.8)
        packet_grad=model.packet[0].weight.grad.norm()
        dynamics_grad=model.transition.weight.grad.norm()
        if step==1:
            assert torch.equal(result,base[batch]) and model.decode[-1].weight.grad.norm()>0
        if step==2:
            assert packet_grad>0 and dynamics_grad>0 and state.var()>0
        optimizer.step()
        values=(cost,raw.mean(),offset,difference,raw[:,:,0].mean(),raw[:,:,:5].mean(),raw[:,:,-5:].mean(),
                d.square().mean(),branch.square().mean(),state.var(),norm,packet_grad,dynamics_grad)
        trace.append([step,*torch.stack(values).detach().cpu().tolist()])
        if step in STEPS:
            torch.save(model.state_dict(),path/f"step{step}.pt")
        if step in VALIDATION:
            model.eval()
            for panel,q in evals:
                risk=(panel.base().cpu()+prediction(model,q,arm)[0]-panel.data["y"].cpu()).square().mean((1,3,4))
                score=pd.DataFrame(risk.numpy()).groupby(panel.data["rows"].file.to_numpy()).mean().mean()
                hold.append(dict(step=step,scope=panel.scope,mse=score.mean(),first=score.iloc[0],
                                 early5=score.iloc[:5].mean(),late5=score.iloc[-5:].mean()))
            model.train()
    assert np.isfinite(trace).all()
    values=["step","objective","mse","between_pair_mse","within_pair_mse","first","early5","late5","energy","state_energy",
            "state_variance","gradient","encoder_gradient","transition_gradient"]
    pd.DataFrame(trace,columns=values).to_csv(path/"train.csv",index=False)
    pd.DataFrame(hold).to_csv(path/"validation.csv",index=False)
    write(path/"order.json",ordered)
    save_receipt(path,"receipt.json",definition=definition,arm=arm,updates=len(ordered),batch_windows=8,
                 parameters=sum(x.numel() for x in model.parameters()),fit_and_evaluation_wall_s=perf_counter()-start)


def run(role,seed,arms):
    torch.backends.cuda.matmul.allow_tf32=False
    source=MatchedWindows()
    archive=HiddenArchive()
    out=ROOT/f"pair_fit/{role}_{seed}"
    out.mkdir(exist_ok=True,parents=True)
    config=out/"definition.json"
    parameters=dict(code=sha_file(__file__),protocol=sha_file(ROOT/"PROTOCOL.md"),captured=sha_file(RECORD/"receipt.json"),
                    data=source.provenance,role=role,seed=seed,arms=list(arms),updates=960,
                    pair_weights=dict(average=.5,difference=1.5),training_windows_per_batch=8,
                    same_registered_cadence_within_training_pair=True,
                    precision="FP32 heads, inherited frozen feature precision")
    if not config.exists():
        write(config,parameters)
    assert read_json(config)==parameters
    scored,signed,models,coverage=[],[],{},[]
    for f,_ in enumerate(FOLDS):
        a,b,targets,matches,*_=source.fold(f)
        cut=len(a.data["rows"])
        active=matched_ids(matches,cut)
        used=active["mixed"]
        ids=(active["measured"],[i-cut for i in active["numerical"]])
        order,n_slots=batch_schedule(a,b,matches,used,role,STEPS[-1],seed+f)
        coverage.append(dict(fold=f,original_pair_slots=n_slots,windows=len(set(i for rows in order for pair in rows for i in pair))))
        moments=scale(f"{role}_{seed}",f)
        feats=tuple(torch.cat(x) for x in zip(*(current_fields(p,archive,j,moments) for p,j in zip((a,b),ids))))
        base=torch.cat((a.base()[ids[0]],b.base()[ids[1]]))
        y=torch.cat((a.data["y"][ids[0]],b.data["y"][ids[1]]))
        held=[(p,current_fields(p,archive,None,moments)) for p in targets]
        for arm in arms:
            key=f"{f}/{arm}"
            folder=out/key
            folder.mkdir(exist_ok=True,parents=True)
            fit(folder,arm,feats,base,y,order,seed,sha_file(config),held)
            models[key]=sha_file(folder/"receipt.json")
            for step in STEPS:
                net=load(folder,step)
                for p,x in held:
                    d,_,_=prediction(net,x,arm)
                    initial=p.base().cpu()
                    assert not d[:,:,0].any()
                    records(scored,p,f,arm,step,seed,initial+d)
                    signed_rows(signed,p,arm,"full_delta",f,seed,step,initial+d,d)
            print("terminal window contrast fit",role,seed,f,arm,flush=True)
    raw=with_columns(pd.DataFrame(scored))
    keys=["scope","file","rate","boundary","arm","checkpoint","seed"]
    assert not raw.duplicated(keys+["lead"]).any() and raw.groupby(keys).lead.nunique().eq(20).all()
    raw.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(signed).to_csv(out/"signed_utility.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(coverage).to_csv(out/"source_coverage.csv",index=False)
    save_receipt(out,"receipt.json",definition=sha_file(config),models=models,updates=len(models)*960,
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--role",choices=ROLES,default="mixed")
    p.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    p.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    args=p.parse_args()
    run(args.role,args.seed,args.arms)
