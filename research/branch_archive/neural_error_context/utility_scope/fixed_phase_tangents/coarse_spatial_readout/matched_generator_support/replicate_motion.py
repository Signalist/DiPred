"""Matched three-seed motion, auxiliary, and Native ablations on the same frozen strong points."""

import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from generator import MODES, draw
from generator_corrector import SupportResidual, features
from innovation_assay import long_rows, measures
from score_innovation_assay import files
from score_phase_tangents import boot, gain
from strong_measured import OOF, joined, packet, measured
from stage_refinement_fields import filestamp
from train_coverage import gradient
from run_generator_support import CACHE, HERE, OUT as MATCHED, lawful


OUT=HERE/"motion_replication"
PREVIOUS=HERE.parent/"local_reference_utility"/"measured_competitors"
SEEDS=(42,7,109)
STEPS=(128,384)
MODES_R=("full_motion","rolled_motion","no_backtest_energy","no_auxiliary","no_explicit_native","history_only")
KEYS=["scope","group","file","rate","origin","boundary","lead","seed"]


def variant(inputs, anchors, mode):
    x,b,h,rate,aux,(energy,oriented)=inputs
    anchor=anchors["strong"]
    if mode in ("no_backtest_energy","no_auxiliary"):
        energy=torch.zeros_like(energy)
    if mode=="no_auxiliary":
        aux={k:anchor for k in MODES}
    if mode=="rolled_motion":
        v=oriented["motion"]
        w=v.roll((1,4),dims=(-2,-1))
        torch.testing.assert_close(v.square().sum((2,4,5)),w.square().sum((2,4,5)),atol=3e-6,rtol=3e-6)
        oriented={**oriented,"motion":w}
    if mode=="no_explicit_native":
        b=anchor
    if mode=="history_only":
        anchor=h
        b=h
    fields=features(x,b,h,anchor,rate,aux,(energy,oriented))
    return dict(query=fields["query"]["motion"],anchor=fields["anchor"],scale=fields["scale"])


def view(f,ix):
    return {k:v[ix] for k,v in f.items()}


@torch.no_grad()
def predict(net,q):
    return torch.cat([net(**view(q,slice(i,i+12))).cpu() for i in range(0,len(q["anchor"]),12)])


def train(f, held, y, seed, ledger, folder):
    torch.manual_seed(seed)
    net=SupportResidual().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.002)
    scale=float((y-f["anchor"]).square().mean())
    first=view(f,slice(0,4))
    assert torch.equal(net(**first),first["anchor"])
    answer={}; logs=[]
    start=perf_counter()
    for i,indices in enumerate(ledger,1):
        ix=torch.as_tensor(indices,device="cuda")
        q=view(f,ix)
        opt.zero_grad(set_to_none=True)
        pred=net(**q)
        e=(y[ix]-pred).square().mean((1,3,4))
        loss=e.mean()
        (loss/scale).backward()
        norm=[gradient(m).item() for m in (net.encode,net.out)]
        assert np.isfinite([loss.item(),*norm]).all()
        if i==2:
            assert min(norm)>0
        logs.append((i,loss.item(),e[:,0].mean().item(),e[:,:5].mean().item(),
                     e[:,-5:].mean().item(),(pred-q["anchor"]).square().mean().item(),*norm))
        opt.step()
        if i in STEPS:
            folder.mkdir(parents=True,exist_ok=True)
            torch.save(net.state_dict(),folder/f"step{i}.pt")
            answer[i]=predict(net,held)
    pd.DataFrame(logs,columns=["step","mse","first","early5","late5","energy","encoder_grad","decoder_grad"]).to_csv(folder/"train.csv",index=False)
    save(folder,seed=seed,updates=len(ledger),params=sum(m.numel() for m in net.parameters()),seconds=perf_counter()-start)
    return answer


def issue_scores(p, seed, scope, step, points, fold):
    mask=torch.ones_like(p.target[:,:1])
    values=[long_rows(p.meta,seed,scope,k,measures(p.target,v,mask,p.anchor,v-p.anchor)).assign(checkpoint=step,fold=fold)
            for k,v in points.items()]
    return pd.concat(values,ignore_index=True)


def include_competitors(primary):
    trusted(PREVIOUS,"leads.csv.gz")
    old=pd.read_csv(PREVIOUS/"leads.csv.gz",low_memory=False)
    names={"direct_raw":"previous_direct","published_expanded_motion":"published_expanded_motion",
           "mixed_direct_motion":"mixed_direct_motion","published_hidden_recurrent":"published_hidden_recurrent"}
    native_ref=primary.query('arm=="native" and checkpoint==384')
    comparator=old[old.arm.isin(names)].copy()
    keys=native_ref[KEYS+["fold"]]
    assert not keys.duplicated(KEYS).any()
    assert not comparator.duplicated(KEYS+["arm"]).any()
    comparator=comparator.drop(columns="fold",errors="ignore").merge(keys,on=KEYS,validate="many_to_one")
    assert len(comparator)==len(keys)*3+len(keys.query('scope=="measured_original"'))
    comparator["arm"]=comparator.arm.map(names)
    joined=[]
    for s in STEPS:
        joined.append(comparator.assign(checkpoint=s))
    return pd.concat([primary,*joined],ignore_index=True)


def summarize(data):
    df=data.assign(first=data.mse.where(data.lead.eq(1)),early5=data.mse.where(data.lead.le(5)),
                   late5=data.mse.where(data.lead.ge(16)))
    metrics=["mse","first","early5","late5","dynamic","mean_field","lag1","lag4"]
    report=[]
    for (scope,checkpoint),cohort in df.groupby(["scope","checkpoint"]):
        for clock, r in (("full",cohort),*((f"rate{k}",v) for k,v in cohort.groupby("rate"))):
            for seed, g in ((0,r),*r.groupby("seed")):
                scored=files(g,["arm"],metrics)
                for metric in metrics:
                    a=scored[metric].unstack("arm")
                    for k in ("rolled_motion","no_backtest_energy","no_auxiliary","no_explicit_native","history_only",
                              "frozen_strong","frozen_history","previous_direct","published_expanded_motion",
                              "mixed_direct_motion","published_hidden_recurrent","native","ordinary_ridge","empirical"):
                        if k in a:
                            report.append(dict(scope=scope,checkpoint=checkpoint,clock=clock,seed=seed,metric=metric,
                                               arm="full_motion",reference=k,**boot(a[["full_motion",k]],gain)))
    return pd.DataFrame(report)


def run():
    setup()
    torch.set_num_threads(4)
    previous=trusted(MATCHED,"leads.csv.gz")
    proof=trusted(OOF,"nested_groups.csv")
    store=Path(os.environ.get("DIPRED_CONTROLLED_TRANSFER_CACHE","/tmp/dipred-controlled-transfer-v1"))
    issue=store/proof["pack"]
    assert filestamp(issue)==previous["issue_proof"]==proof["pack_sha256"] and proof["no_stored_future_targets"]
    bundle=torch.load(issue,map_location="cpu",weights_only=True)
    data=measured()
    complete=joined(data)
    all_rows=[]
    for j,old_fold in enumerate(bundle["folds"]):
        scope=old_fold["scope"]
        source=packet(old_fold["source"],old_fold["source_issue"],complete)
        target=packet(old_fold["outer"],old_fold["outer_issue"],data[scope])
        aux_cert=trusted(MATCHED/str(j),"leads.csv.gz")
        auxiliary=CACHE/aux_cert["auxiliary_issue"]
        assert filestamp(auxiliary)==aux_cert["auxiliary_sha256"]
        aux=torch.load(auxiliary,map_location="cpu",weights_only=True)
        sx,points=lawful(source,aux["fitting"])
        vx,current=lawful(target,aux["held"])
        y=source.target.cuda()
        source_features={k:variant(sx,points,k) for k in MODES_R}
        held_features={k:variant(vx,current,k) for k in MODES_R}
        comparisons={**target.references,"frozen_strong":target.anchor,"frozen_history":target.history}
        folder=OUT/str(j)
        stage=[]
        for seed in SEEDS:
            ledger=draw(source.meta,STEPS[-1],seed)
            root=folder/str(seed)
            adjusted={k:train(source_features[k],held_features[k],y,seed,ledger,root/k) for k in MODES_R}
            for step in STEPS:
                p={k:v[step] for k,v in adjusted.items()}
                stage.append(issue_scores(target,seed,scope,step,{**p,**comparisons},j))
            pd.DataFrame(ledger).to_csv(root/"draws.csv",index=False,header=False)
            save(root,seed=seed,scope=scope,fold=j)
        relevant=pd.concat(stage,ignore_index=True)
        relevant.to_csv(folder/"leads.csv.gz",index=False,compression=GZIP)
        save(folder,base_auxiliaries=aux_cert["auxiliary_sha256"],reference_data=proof["pack_sha256"],
             fit_windows=len(source.obs),held_windows=len(target.obs),fold=j)
        all_rows.append(relevant)
        print("Replicated motion fold",j,scope,flush=True)
    complete=include_competitors(pd.concat(all_rows,ignore_index=True))
    complete.to_csv(OUT/"leads.csv.gz",index=False,compression=GZIP)
    raw_screen=pd.read_csv(MATCHED/"leads.csv.gz",low_memory=False).query('role=="held" and reference=="strong" and arm=="motion"')
    replay=complete.query('arm=="full_motion" and seed==42')
    rows=raw_screen.merge(replay,on=KEYS+["checkpoint"],validate="one_to_one")
    assert len(rows)==len(raw_screen)==len(replay)
    np.testing.assert_allclose(rows.mse_x,rows.mse_y,atol=1e-9,rtol=4e-6)
    results=summarize(complete)
    results.to_csv(OUT/"paired.csv",index=False)
    save(OUT,code=filestamp(__file__),protocol=filestamp(HERE/"MOTION_PROTOCOL.md"),seed42_parity=float((rows.mse_x-rows.mse_y).abs().max()),
         planned_seeds=SEEDS,updates=len(bundle["folds"])*len(SEEDS)*len(MODES_R)*STEPS[-1],
         reference_data=proof["pack_sha256"],strong_comparators=filestamp(PREVIOUS/"receipt.json"),
         new_native_denoises=0,new_confirmation_opened=0)
    subset=results.query('checkpoint==384 and clock=="full" and seed==0 and metric=="mse"')
    print(subset[["scope","reference","effect_pct","file_lo","file_hi"]].to_string(index=False),flush=True)


if __name__=="__main__":
    run()
