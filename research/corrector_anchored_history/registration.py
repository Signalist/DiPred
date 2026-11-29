"""Register identities and choices from metadata before any new fit."""
from collections import defaultdict
from random import Random

from research.corrector.run import sha
from research.corrector_spacetime_validation.fit import atomic_json
from research.corrector_window_study.data import ROOT, read_json

from .run import ARMS, OUT, PRIOR, REFINEMENT

REGISTRATION=("PROTOCOL.md","hypotheses.json","experiment_plan.json","data_roles.json",
              "reference_plan.json","evaluation_plan.json")


def split_tracks(cases, files, seed=42):
    grouped=defaultdict(set)
    for c in cases:
        if c["file"] in files:
            grouped[c["re"]].add(c["file"])
    rng=Random(seed)
    folds=[[],[]]
    for re in sorted(grouped):
        tracks=sorted(grouped[re])
        rng.shuffle(tracks)
        first=min(range(2),key=lambda i:(len(folds[i]),i))
        for i,file in enumerate(tracks):
            folds[(first+i)%2].append(file)
    assert all(folds) and set(folds[0]).isdisjoint(folds[1])
    assert set(folds[0]+folds[1])==set(files)
    return [sorted(group) for group in folds]


def verified_study(path):
    proof=read_json(path/"artifact_audit.json")
    assert proof["passed"] and proof["freeze_sha256"]==sha(path/"FROZEN.json")
    return read_json(path/"FROZEN.json"),proof


def verified_model(path, name):
    frozen,proof=verified_study(path)
    record=frozen["models"][name]
    row=record["final"]
    file=ROOT/record["directory"]/row["checkpoint"]
    assert sha(file)==row["sha256"]==proof["checkpoints"][str(file.relative_to(ROOT))]
    return record


def register():
    OUT.mkdir(parents=True,exist_ok=True)
    assert not any((OUT/name).exists() for name in REGISTRATION[1:]), "Registration already exists"
    assert (OUT/"PROTOCOL.md").is_file()
    previous,audit=verified_study(PRIOR)
    assert previous["selection"]["previous_final"]=="ID_TM2"
    source=read_json(PRIOR/"triplet_manifest.json")
    assert sha(PRIOR/"triplet_manifest.json")==previous["bindings"]["triplet_manifest.json"]
    assert sha(PRIOR/"scores.csv")==audit["files"]["scores.csv"]
    cases=source["train"]["cases"]
    all_files={c["file"] for c in cases}
    assert len(cases)==822 and len(all_files)==46
    datasets=read_json(PRIOR/"outer_plan.json")
    cohorts={"main":[],**{key:datasets[key]["held_files"] for key in ("upper","lower")}}
    plan={}
    for scope, withheld in cohorts.items():
        train=all_files-set(withheld)
        folds=split_tracks(cases,train)
        plan[scope]=dict(active=sorted(train),holdout=sorted(withheld),folds=[
            dict(held=f,training=sorted(train-set(f)),inner=split_tracks(cases,train-set(f)))
            for f in folds])
    i0=verified_model(REFINEMENT,"I0_TM1_rho03")
    old=verified_model(PRIOR,"ID_TM2")
    early=read_json(PRIOR/"FROZEN.json")["models"]["I0_MSE"]
    old_candidates={key:verified_model(PRIOR,key) for key in ("IB_MSE","IB_EN","ID_MSE","ID_EN","ID_TM2")}
    assert i0["final"]["step"]==6000 and i0["config"]["first"]==1000
    atomic_json(OUT/"reference_plan.json",dict(scopes=plan,seed=42,train_reference_budget=26,
        inference_reference="complete frozen weights",i0=i0,old_id=old,engineering_i0=early,old_candidates=old_candidates,
        outer_s3="verify and reuse identical archived complete subtraining S3 with frozen Native preprocessing"))
    atomic_json(OUT/"experiment_plan.json",dict(
        seed=42,candidates=[f"{name}_{loss}" for name in ARMS for loss in ("MSE","EN")],
        outer={"upper":25482,"lower":8863},rho=.3,beta_fallback=.1,branch_step=1000,
        steps=[0,50,100,250,500,750,1000,1500,2000,3000,4000,5000,6000],
        max_training=72,reference_budget=26,main_budget=16,outer_scored_budget=12,extension_budget=6,
        extension_rule="No optional fits unless an ambiguity in the completed development controls has a discriminating registered test",
        donor_seed=42,donor_slack=20))
    atomic_json(OUT/"data_roles.json",dict(parent="efc94e91c12a2d34d92678561908a4d84409346a",
        previous_freeze=sha(PRIOR/"FROZEN.json"),previous_manifest=sha(PRIOR/"triplet_manifest.json"),
        previous_id="ID_TM2",train_windows=822,train_tracks=46,development_windows=24,development_tracks=12,
        reused_native=True,held_reference_scores_open_only_after_final_freeze=True,source_backbone=previous["backbone"]))
    atomic_json(OUT/"evaluation_plan.json",dict(
        policies=["final","selected"],cohorts={"development":24,"historical_test":24,"period":96,
                    "period_new":48,"period_extended":168,"holdout_upper":None,"holdout_lower":None},
        bootstrap={"unit":"trajectory","draws":10000,"seed":42},movie_fields=("R","E0","E1","q","final_error"),
        case=dict(file="26700_0.h5",start=400,lead=10),interventions=["correct","wrong","zero","reverse","half","one_and_half"],
        search_alpha=False,historical_cohorts_share_tracks=True,prior_historical_manifests={
            f:sha(PRIOR/f) for f in ("period_plan.json","later_plan.json")},
        criteria="Promote only with improvement versus both B and A0 on historical and both pressure regimes, and positive intervals for both historical contrasts. Otherwise retain a tested frozen runtime."))
    atomic_json(OUT/"hypotheses.json",dict(
        P1="History versus B",P2="History versus A0 with the same loss",P3="AE1 versus AE0 with the same loss",
        P4="AE0 versus AR with the same loss",P5="Correct training versus shuffled training on correct history",
        P6="Anchored history versus ordinary history with the same representation and loss",P7="Frozen candidate versus old S3, I0 and ID_TM2",
        stopping="Fixed 6000 steps, separate development early-stop. Stop optional fits on insufficient discriminating development evidence or budget. No test-informed changes."))
    print("REGISTERED",{k:[len(f["held"]) for f in v["folds"]] for k,v in plan.items()},flush=True)
