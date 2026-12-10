"""Retest local direct corrections against the released nested measured neural point."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from differential_data import Support
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from innovation_assay import long_rows, measures
from score_innovation_assay import files, shared_clock
from stage_refinement_fields import filestamp
from score_phase_tangents import boot, gain
import train_coverage as old

import train_local_reference as trial
from reference_data import Packet, ids_allowed, measured


HERE=Path(__file__).resolve().parent
RESEARCH=HERE.parents[3]
PREVIOUS=RESEARCH/"utility_scope"/"material_innovation"/"vorticity_balance"
PREVIOUS=PREVIOUS if PREVIOUS.is_dir() else HERE.parent.parent.parent/"material_innovation"/"vorticity_balance"
OOF=PREVIOUS/"measured_source_transfer"/"direct_oof"
MOTION=PREVIOUS/"conditional_temporal_coupling"/"direct_replication"/"42"
OUT=HERE/"strong_measured"
KEYS=["file","group","boundary","rate"]
STEPS=(128,384)
MODES=("direct_raw","direct_signed","direct_shifted")


def joined(data):
    meta=[]; f=[]; checks={}
    for name,p in data.items():
        meta.append(p.meta.assign(scope_family=name))
        f.append(p)
        checks[name]=p.identity
    m=pd.concat(meta,ignore_index=True)
    assert not m.duplicated(KEYS).any()
    def field(name):
        return torch.cat([getattr(t,name) for t in f])
    return Packet(m,field("obs"),field("target"),field("native"),field("history"),field("anchor"),{},checks)


def packet(rows,target_free_issue,domain):
    known=domain.meta[KEYS].reset_index(names="packet_index")
    expected=pd.DataFrame(rows)
    match=expected.merge(known,on=KEYS,validate="one_to_one")
    assert len(match)==len(expected) and match[KEYS].equals(expected[KEYS])
    i=match.packet_index.to_numpy()
    meta=domain.meta.iloc[i].reset_index(drop=True)
    assert torch.isfinite(target_free_issue).all()
    source=dict(**domain.identity,selected_originals=meta.file.nunique())
    return Packet(meta,domain.obs[i],domain.target[i],domain.native[i],domain.history[i],
                  target_free_issue,{k:v[i] for k,v in domain.references.items()},source)


def with_context(p,arm):
    e=p["backtest"]
    if arm=="direct_raw":
        e=torch.zeros_like(e)
    if arm=="direct_shifted":
        alt=e.roll((max(1,e.shape[-2]//4),max(1,e.shape[-1]//2)),dims=(-2,-1))
        torch.testing.assert_close(e.square().sum((1,3,4)),alt.square().sum((1,3,4)),rtol=2e-6,atol=1e-9)
        e=alt
    return dict(p,backtest=e)


def summarize(reports):
    values=reports.assign(first=reports.mse.where(reports.lead.eq(1)),early5=reports.mse.where(reports.lead.le(5)),
                          late5=reports.mse.where(reports.lead.ge(16)))
    rows=[]
    for (scope,checkpoint),group in values.groupby(["scope","checkpoint"]):
        choices=[("full",group),*((f"rate{k}",q) for k,q in group.groupby("rate")),
                 *((f"matched{k}",q) for k,q in shared_clock(group).groupby("rate"))]
        for clock,q in choices:
            metrics=("mse",) if clock.startswith("matched") else ("mse","first","early5","late5","mean_field","dynamic","lag1","lag4")
            tab=files(q,["arm"],metrics)
            for m in metrics:
                z=tab[m].unstack("arm")
                for a in MODES:
                    for b in ("direct_raw","direct_shifted","frozen_direct","ordinary_ridge","measured_mean","mixed_direct_motion"):
                        if a!=b and b in z:
                            rows.append(dict(scope=scope,checkpoint=checkpoint,clock=clock,metric=m,arm=a,reference=b,
                                             **boot(z[[a,b]],gain)))
    return pd.DataFrame(rows)


def run():
    setup()
    torch.set_num_threads(4)
    helper=Support()
    data=measured()
    whole=joined(data)
    proof=trusted(OOF,"nested_groups.csv")
    assert proof["no_stored_future_targets"] and proof["new_confirmation_opened"]==0
    cache=Path(os.environ.get("DIPRED_CONTROLLED_TRANSFER_CACHE","/tmp/dipred-controlled-transfer-v1"))
    bundle=cache/proof["pack"]
    assert filestamp(bundle)==proof["pack_sha256"]
    info=torch.load(bundle,map_location="cpu",weights_only=True)
    assert set(info)=={"definition","folds"} and info["definition"]==proof["definition"]
    trusted(MOTION,"physical_leads.csv.gz")
    old_scores=pd.read_csv(MOTION/"physical_leads.csv.gz")
    best=old_scores[old_scores.arm.eq("mixed_direct_motion")&old_scores.checkpoint.eq(480)]
    results=[]
    for j,fold in enumerate(info["folds"]):
        allowed=packet(fold["source"],fold["source_issue"],whole)
        fixed=packet(fold["outer"],fold["outer_issue"],data[fold["scope"]])
        i,removals=ids_allowed(allowed,fixed)
        assert len(i)==len(allowed.obs)
        assert set(fixed.meta.group).isdisjoint(allowed.meta.group)
        group_source=pd.read_csv(OOF/"nested_groups.csv").query("fold==@j")
        assert set(allowed.meta.group)==set(group_source.group)
        features=trial.features(allowed,helper)
        held=trial.features(fixed,helper)
        true=allowed.target.cuda()
        scale=float(trial.physical(features["anchor"],true)[0].mean())
        draws=old.draws(allowed.meta,42,STEPS[-1])
        folder=OUT/str(j)
        for match in MODES:
            trial.fit("parallel_direct",with_context(features,match),true,draws,scale,folder/match,STEPS)
        markers=fixed.meta[KEYS]
        trial_rows=[]
        for step in STEPS:
            predictions={}
            for a in MODES:
                d=folder/a
                trusted(d,f"step{step}.pt")
                net=trial.LocalCorrector("parallel_direct").cuda().eval()
                net.load_state_dict(torch.load(d/f"step{step}.pt",map_location="cpu",weights_only=True))
                predictions[a]=trial.snapshot(net,with_context(held,a),fixed.target)
            a,y=fixed.anchor,fixed.target
            competitors={**fixed.references,"frozen_direct":a}
            fields={**competitors,**predictions}
            for name,forecast in fields.items():
                stats=measures(y,forecast,torch.ones_like(y[:,:1]),a,forecast-a)
                trial_rows.append(long_rows(fixed.meta,42,fold["scope"],name,stats).assign(checkpoint=step))
            incumbent=best[best.scope.eq(fold["scope"])].merge(markers,on=KEYS,validate="many_to_one")
            assert len(incumbent)==20*len(fixed.obs)
            trial_rows.append(incumbent.assign(checkpoint=step))
        summaries=pd.concat(trial_rows,ignore_index=True)
        key=["file","scope","rate","boundary","arm","checkpoint","lead"]
        assert not summaries.duplicated(key).any()
        summaries.to_csv(folder/"leads.csv.gz",compression=GZIP,index=False)
        pd.DataFrame(draws).to_csv(folder/"draws.csv",index=False,header=False)
        allowed.meta[KEYS].to_csv(folder/"source_rows.csv",index=False)
        fixed.meta[KEYS].to_csv(folder/"held_rows.csv",index=False)
        save(folder,scope=fold["scope"],states=proof["pack_sha256"],removals=removals,training=allowed.identity,
             groups=sorted(map(int,fixed.meta.group.unique())),fit_groups=sorted(map(int,allowed.meta.group.unique())),
             updated=len(MODES)*STEPS[-1],new_native_denoises=0,new_confirmation_opened=0)
        results.append(summaries)
        print(j,fold["scope"],len(fixed.obs),"matched strong-reference fits complete",flush=True)
    joined_=pd.concat(results,ignore_index=True)
    joined_.to_csv(OUT/"leads.csv.gz",compression=GZIP,index=False)
    summary=summarize(joined_)
    summary.to_csv(OUT/"paired.csv",index=False)
    save(OUT,code=filestamp(__file__),protocol=filestamp(HERE/"STRONG_MEASURED_PROTOCOL.md"),seed=42,
         article_model=filestamp(OOF/"receipt.json"),reference_motion=filestamp(MOTION/"receipt.json"),
         fit_code=filestamp(trial.__file__),updates=len(MODES)*len(results)*STEPS[-1],folds=len(results),
         new_native_denoises=0,new_confirmation_opened=0)
    print(summary.query('checkpoint==384 and clock=="full" and metric=="mse"').round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
