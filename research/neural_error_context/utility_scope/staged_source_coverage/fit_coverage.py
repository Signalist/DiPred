"""Train the two registered source swaps with identical staged predictors."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from audit_coverage import write
from build_relative_source import OUT as SOURCE
from assembled_packets import store_common
from causal_transport import AXES, CausalHead, OUT as PREVIOUS, banks, fit
from continuous_head import ContinuousPacket
from dataset_v5 import LOCAL
from dense_hindcast import support_error
from direction_data import physical
from episode_data import Support
from fit_continuous import STAGES, edges
from fit_dynamic import setup
from fit_phase import GZIP, output_rows, save, trusted
from fit_shear_transfer import OUT as SCHEDULE
from history_basis import XOnlyCenter
from infer_staged_phase import pack
from kinematics_data import digest
from prepare_members import hash_array
from replay_opened_geometries import verified
from revision_data import Context

HERE=Path(__file__).resolve().parent
OUT=HERE/"fit"
COVERAGE=HERE.parent/"staged_action_utility"
PREFLIGHT=COVERAGE/"sim_source_preflight"
SUBS=COVERAGE/"coverage_schedule"
DIRECT="causal_direct"
SEED=42
ARMS=("same_domain","new_domain")
BASE="early_axis_scalar"
METADATA=["domain","panel","file","origin","rate","input_sha256","target_sha256"]


@torch.inference_mode()
def frozen_inputs(raw, context, history, aux):
    selected, past, observed = [], [], []
    for x,b,v in zip(raw["x"].split(6),raw["b"].split(6),raw["v"].split(6)):
        state=x.cuda()
        _,comp=context(state,b.cuda(),v.cuda(),benchmarks=True)
        selected.append(comp["ordinary_ridge"].cpu())
        past.append(physical(history(state)[0]).cpu())
        observed.append(support_error(state,aux).cpu())
    return dict(x=raw["x"],native=raw["b"],simple_refit=raw["simple"],strict_history=torch.cat(past),
                ordinary_ridge=torch.cat(selected),error=torch.cat(observed))


def new_source(plan):
    trusted(PREFLIGHT,"registered.csv.gz")
    rows=pd.read_csv(PREFLIGHT/"registered.csv.gz",low_memory=False)
    selected=plan.new_domain_input_sha256.drop_duplicates()
    roster=rows.set_index("input_sha256").loc[selected.to_list()].reset_index()
    assert roster.eligible.all() and roster.rate.eq(1).all()
    assert roster.groupby("domain").file.nunique().to_dict()=={"numerical_cylinder":4,"numerical_fsi":4}
    raw={}
    for name,r in roster.groupby("cache"):
        file=LOCAL/"sim_fit"/name
        assert r.cache_hash.nunique()==1 and digest(file)==r.cache_hash.iloc[0]
        book=torch.load(file,map_location="cpu",weights_only=True)
        for a in r.itertuples():
            v={key:b[a.case_index] for key,b in book.items()}
            assert hash_array(v["x"].contiguous())==a.input_sha256 and hash_array(v["y"].contiguous())==a.target_sha256
            raw[a.input_sha256]=v
    cache={k:torch.stack([raw[i][k] for i in selected]) for k in next(iter(raw.values()))}
    assert len(cache["x"])==len(roster)
    return roster.assign(panel="additional_source",phase="fit",role="registered_source",stratum="registered"),cache


def union(a,b):
    first,second=a.features,b.features
    q,r=first.phase,second.phase
    assert set(q.phase)==set(r.phase) and set(q.support)==set(r.support)
    def both(x,y):
        return torch.cat((x,y),0)
    f=replace(q,shared=both(q.shared,r.shared),phase={k:both(q.phase[k],r.phase[k]) for k in q.phase},
              support={k:both(q.support[k],r.support[k]) for k in q.support},
              scale=both(q.scale,r.scale),anchor=None)
    pack=replace(first,x=both(first.x,second.x),anchor=None,unit=None,phase=f,difference=both(first.difference,second.difference))
    return ContinuousPacket(pack,both(a.anchor,b.anchor),None,None,both(a.raw_difference,b.raw_difference))


def plan(where):
    trusted(SUBS,"substitutions.csv.gz")
    trusted(SOURCE,"folds.csv.gz")
    original=SCHEDULE/str(SEED)
    trusted(original,"draws.csv.gz")
    registered=pd.read_csv(SOURCE/"folds.csv.gz",low_memory=False)
    reference=pd.read_csv(original/"draws.csv.gz").source_index.to_numpy().reshape(-1,8)
    changes=pd.read_csv(SUBS/"substitutions.csv.gz",low_memory=False)
    s=changes.step.to_numpy()-1
    j=changes.slot.to_numpy()
    assert (reference[s,j]==changes.original_index.to_numpy()).all()
    assert registered.input_sha256.iloc[reference[s,j]].tolist()==changes.orig_input.tolist()

    r,raw=new_source(changes)
    changed={}
    old=reference.copy()
    old[s,j]=changes.same_domain_index.to_numpy()
    assert registered.input_sha256.iloc[old[s,j]].tolist()==changes.same_domain_input_sha256.tolist()
    changed["same_domain"]=old
    positions={v:len(registered)+i for i,v in enumerate(r.input_sha256)}
    wider=reference.copy()
    wider[s,j]=changes.new_domain_input_sha256.map(positions).to_numpy()
    changed["new_domain"]=wider
    record=pd.concat((registered,r),ignore_index=True)
    for name,table in changed.items():
        assert (np.any(table!=reference,axis=1).sum()==len(s)) and np.max((table!=reference).sum(1))==1
        assert all(len(set(record.file.iloc[ix]))==8 for ix in table)
        audit=record.iloc[table.flatten()][METADATA].reset_index(drop=True)
        audit["index"]=table.flatten()
        audit["step"]=np.repeat(np.arange(1,len(table)+1),8)
        audit["slot"]=np.tile(np.arange(8),len(table))
        audit["replacement"]=(table!=reference).flatten()
        audit.to_csv(where/f"{name}_schedule.csv.gz",index=False,compression=GZIP)
    return registered,r,raw,reference,changed,changes


@torch.inference_mode()
def opened(context,history,aux):
    roster,source,removed,identity=verified()
    assert not removed
    panel=[]
    for domain,r in roster.groupby("domain"):
        rows=r.assign(panel=domain,phase="opened_replication",role="development",stratum="opened",member=0)
        idx=r.index.to_numpy()
        raw={key:v[idx] for key,v in source.items()}
        bits=frozen_inputs({key:v for key,v in raw.items() if key!="y"},context,history,aux)
        panel.append((rows,{"y":raw["y"],"native":raw["b"]},pack(rows,bits)))
    return panel,identity


def prepare(where=OUT):
    where.mkdir(exist_ok=True)
    torch.manual_seed(SEED)
    registered,r,raw,ref,changed,changes=plan(where)
    p,w,y,known,identity=banks()
    assert len(p.anchor)==len(registered)
    # No target is available to any of these packet construction calls.
    context,history,aux=Context(),XOnlyCenter(),Support()
    assert history.issue.native is None
    bits=frozen_inputs({k:v for k,v in raw.items() if k!="y"},context,history,aux)
    additional=pack(r,bits)
    panel,opened_sha=opened(context,history,aux)
    w_orig=w[changes.original_index.to_numpy()]
    assert torch.equal(w_orig,w_orig[0].expand_as(w_orig))
    w_extra=w_orig[0].expand(len(r))
    data=union(p,additional)
    combined_y=torch.cat((y,raw["y"].to(y.device)),0)
    scales=torch.cat((w,w_extra),0)
    for draw in changed.values():
        assert torch.equal(scales[draw],w[ref])
    base_error=(combined_y-data.anchor).square().mean(AXES)
    r["point_mse"]=base_error[len(p.anchor):].cpu().numpy()
    r["slot_loss_scale"]=float(w_orig[0])
    r.to_csv(where/"selected_source.csv",index=False)

    note=changes[["step","slot","original_index","same_domain_index","orig_file","same_domain_file","new_domain_file",
                  "new_domain_domain","new_domain_input_sha256"]].copy()
    note["new_index"]=changed["new_domain"][changes.step.to_numpy()-1,changes.slot.to_numpy()]
    for label,idx in (("original","original_index"),("same","same_domain_index"),("wider","new_index")):
        note[f"{label}_base_risk"]=base_error[note[idx].to_numpy()].cpu().numpy()
    note.to_csv(where/"slot_base_risk.csv",index=False)
    spec=where/"definition.json"
    write(spec,dict(code=digest(Path(__file__)),protocol=digest(HERE/"PROTOCOL.md"),data=identity,
                    original=digest(PREVIOUS/str(SEED)/"receipt.json"),registered=digest(SUBS/"receipt.json"),
                    preflight=digest(PREFLIGHT/"receipt.json"),sim_windows=len(r),opened=opened_sha,
                    schedule={a:digest(where/f"{a}_schedule.csv.gz") for a in ARMS},
                    fixed_loss_weights=True,unchanged_first=True))
    return data,combined_y,scales,changed,known,panel,digest(spec)


def load_head(p,source,step):
    name=f"step{step}.pt"
    trusted(source,name)
    net=CausalHead(p.features.phase.shared.shape[1]).cuda().eval()
    net.load_state_dict(torch.load(source/name,map_location="cpu",weights_only=True))
    return net


def gradients(data,y,w,where):
    items=pd.read_csv(OUT/"slot_base_risk.csv")
    row=pd.concat([q.iloc[::12] for _,q in items.groupby("new_domain_domain")]).sort_values("step")
    torch.manual_seed(SEED)
    model=CausalHead(data.features.phase.shared.shape[1]).cuda()
    terms=[]
    for j in row.itertuples():
        sample=torch.tensor([j.original_index,j.same_domain_index,j.new_index],device=y.device)
        pred,_,_=model(data,sample,DIRECT)
        cost=(pred-y[sample]).square().mean(AXES)/w[sample]
        for i,label in enumerate(("original","same_domain","new_domain")):
            pars=torch.autograd.grad(cost[i],model.parameters(),retain_graph=i<2,allow_unused=True)
            norm=sum(a.square().sum() for a in pars if a is not None).sqrt()
            terms.append(dict(step=j.step,arm=label,geometry=j.new_domain_domain if i==2 else "rayleigh_benard",
                              base_scaled_loss=float(cost[i].detach()),gradient_norm=float(norm.detach())))
    pd.DataFrame(terms).to_csv(where,index=False)


def evaluate(name,p,location,held,opened_book,seed,frames,transitions):
    for step in STAGES:
        net=None if name==BASE else load_head(p,location,step)
        with torch.inference_mode():
            for r,b,q in (*held,*opened_book):
                base=q.anchor.cpu()
                if net is None:
                    v=base
                else:
                    ids=torch.arange(len(r),device=q.anchor.device)
                    v=torch.cat([net(q,j,DIRECT)[0].cpu() for j in ids.split(12)])
                assert torch.equal(v[:,:,0],base[:,:,0])
                rows=r.copy()
                if "stratum" not in rows:
                    rows["stratum"]="all"
                output_rows(frames,rows,name,step,seed,v,b["y"],base)
                transitions.extend(edges(rows,base,v,b["y"],name,step,seed))


def run():
    setup()
    OUT.mkdir(exist_ok=True)
    torch.manual_seed(SEED)

    common=prepare()
    store_common(OUT,common)
    data,y,w,draw,held,opened_book,spec=common
    gradients(data,y,w,OUT/"initial_slot_gradients.csv")
    frames,transitions,stamps=[],[],{}
    for arm in ARMS:
        folder=OUT/arm
        fit(folder,data,y,w,draw[arm],DIRECT,SEED,spec)
        stamps[arm]=digest(folder/"receipt.json")
        evaluate(arm,data,folder,held,opened_book,SEED,frames,transitions)
        print(arm,"training and physical scoring done",flush=True)
    evaluate("original",data,PREVIOUS/str(SEED)/DIRECT,held,opened_book,SEED,frames,transitions)
    evaluate(BASE,data,None,held,opened_book,SEED,frames,transitions)
    report=pd.DataFrame(frames)
    assert report.groupby(["input_sha256","arm","checkpoint"]).lead.nunique().eq(20).all()
    report.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.concat(transitions,ignore_index=True).to_csv(OUT/"edges.csv.gz",index=False,compression=GZIP)
    save(OUT,code=digest(Path(__file__)),definition=spec,fits=stamps,updates=960,
         new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    run()
