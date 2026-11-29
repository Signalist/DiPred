"""Run the sealed temporal transfer and stress-test evaluation."""
import csv
from statistics import mean
from types import SimpleNamespace

import numpy as np
import torch

from research.corrector.run import sha
from research.corrector_anchored_history.references import materialize_norm
from research.corrector_anchored_history.stack import full_main
from research.corrector_incremental_factorial.core import step_row
from research.corrector_residual_feedback.data import guard
from research.corrector_spacetime_validation.fit import atomic_json
from research.corrector_window_study.data import read_json

from .candidates import baseline_outputs,candidate_output
from .development import keyed_table
from .historical import pressure_archive,pressure_views,temporal_views
from .history_analysis import summarize
from .metrics import measures,observables
from .protocol import ANCHORED,FOCAL,OUT
from .references import basis_from,load_archive
from .time_data import add_times,expanded_development


def independent_score(data,estimate):
    groups={}
    for case,p,y,correction in zip(data.cases,data.p,data.y,estimate):
        p,y,correction=(x.detach().cpu().numpy().astype(np.float64,copy=False) for x in (p,y,correction))
        score=np.mean(np.square(p+correction-y),dtype=np.float64)
        groups.setdefault(case["file"],[]).append(float(score))
    return mean(mean(v) for v in groups.values())


@torch.inference_mode()
def assess(study,view,scope,models,frozen,basis,pressure=False):
    policies={label:{k:int(item[key]) for k,item in models.items()} for label,key in (("fixed","fixed"),("archived_early","archived_early"))}
    if not pressure:
        for label in ("old","extended","early","archived_old","archived_early"):
            winner=frozen["selections"][label]
            selected={winner["arm"]:winner["step"]}
            for name in ("A0_EN","ID_TM2"):
                if name!=winner["arm"]:
                    selected[name]=models[name]["fixed"]
            policies[f"rule_{label}"]=selected
    baseline=baseline_outputs(view)
    cache={}
    rows,checks,independent=[],[],[]
    for policy,wanted in policies.items():
        values=dict(baseline)
        for arm,step in wanted.items():
            if arm in baseline:
                continue
            if (arm,step) not in cache:
                value=candidate_output(study,view,models[arm],step,basis)
                assert torch.isfinite(value).all()
                altered=SimpleNamespace(**vars(view))
                altered.target=view.target.roll(1,0)+.03125
                altered.data=SimpleNamespace(**vars(view.data))
                altered.data.y=view.data.y.roll(1,0)+.03125
                if arm in FOCAL or policy.startswith("rule_"):
                    assert torch.equal(value,candidate_output(study,altered,models[arm],step,basis))
                cache[arm,step]=value
                row=step_row(models[arm]["spec"],step)
                checks.append(dict(split=scope,arm=arm,step=step,sha256=row["sha256"],
                                   future_blind_checked=arm in FOCAL or policy.startswith("rule_")))
            values[arm]=cache[arm,step]
        for arm,value in values.items():
            axes=("window","lead","channel","lead_channel","mode") if arm in FOCAL and policy=="fixed" else ("window","lead","channel")
            loss="MSE" if arm.endswith("_MSE") else "EN"
            control=values.get(f"A0_{loss}")
            if arm.endswith("_double"):
                control=values.get("A0_EN_double",control)
            rows.extend(measures(view,value,control,basis,study.norm["std"],scope,arm,policy,axes))
            if (policy=="fixed" and arm in FOCAL) or (policy.startswith("rule_") and arm in wanted):
                independent.append(dict(split=scope,policy=policy,arm=arm,mse=independent_score(view.data,value)))
    features=[dict(r,split=scope) for r in observables(view)]
    return rows,features,checks,independent


def verify_replay(scores):
    audit=read_json(ANCHORED/"artifact_audit.json")
    file=ANCHORED/"scores.csv"
    assert sha(file)==audit["files"]["scores.csv"]
    with file.open(newline="") as handle:
        old={(r["split"],r["arm"]):float(r["mse"]) for r in csv.DictReader(handle) if r["policy"]=="final"}
    values=[]
    for row in scores:
        key=(row["split"],row["arm"])
        if key not in old or row["policy"]!="fixed" or row["split"]=="development_extended":
            continue
        error=abs(old[key]-row["mse"])
        assert error<2e-10,(key,old[key],row["mse"])
        values.append(dict(split=key[0],arm=key[1],archive_mse=old[key],new_mse=row["mse"],absolute_error=error))
    assert len(values)>100
    keyed_table(OUT/"archive_reproduction.csv",values)
    return dict(rows=len(values),max_error=max(r["absolute_error"] for r in values))


def evaluate(study,frozen):
    assert guard(OUT)==frozen
    from .publication import benchmark
    from .release import deliver

    lineage,reference,archive=load_archive()
    basis=basis_from(archive)
    all_rows,all_features,checks,independent=[],[],[],[]
    reference_ids={}
    def collect(label,view,specs,pressure=False):
        allm,features,evidence,own=assess(study,view,label,specs,frozen,basis,pressure)
        all_rows.extend(allm)
        all_features.extend(features)
        checks.extend(evidence)
        independent.extend(own)
        reference_ids[label]=view.identity
        print("SCORED",label,len(view.data.cases),flush=True)

    dev,_,_=study.get("development")
    norm=materialize_norm(frozen["normalization"],dev.p)
    dev=add_times(study,dev)
    view=full_main(study,dev,reference,basis,norm,frozen["scale"],"development")
    collect("development",view,frozen["models"])
    expanded=expanded_development(study,dev)
    devlong=full_main(study,expanded,reference,basis,norm,frozen["scale"],"development_extended")
    assert devlong.identity==frozen["development_identity"]
    collect("development_extended",devlong,frozen["models"])
    del expanded,devlong
    for scope,data in temporal_views(study,frozen,reference,basis):
        collect(scope,data,frozen["models"])
    for scope,pressure,pool in pressure_views(study,archive,basis):
        collect(scope,pressure,pool,True)
    tables=summarize(all_rows,all_features,read_json(OUT/"observable_thresholds.json"))
    keyed_table(OUT/"window_scores.csv",[r for r in all_rows if r["axis"]=="window"])
    keyed_table(OUT/"observable_windows.csv",all_features)
    local=[dict(r,archive="anchored_history",baseline_identity="reconstructed historical stress-test B")
           for r in tables["scores"] if r["split"].startswith("holdout_")]
    keyed_table(OUT/"holdout_results.csv",[*local,*pressure_archive()])
    theory={(r["split"],r["policy"],r["arm"]):r["mse"] for r in tables["scores"]}
    for i in independent:
        i["absolute_error"]=abs(i["mse"]-theory[i["split"],i["policy"],i["arm"]])
        assert i["absolute_error"]<1e-15
    replay=verify_replay(tables["scores"])
    runtime=benchmark(study,view,frozen,basis)
    atomic_json(OUT/"verification.json",dict(freeze_sha256=sha(OUT/"FROZEN.json"),references=reference_ids,checks=checks,
                numpy_recomputed=independent,replay=replay,runtime=runtime,training_cost=frozen["training_cost"],
                scores=len(tables["scores"]),lead_scores=len(tables["leads"])))
    deliver(frozen)
