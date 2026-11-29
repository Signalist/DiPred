"""Bind the development decision before historical evaluation and audit delivery."""
from collections import Counter, defaultdict
from csv import DictReader
from math import cos, isfinite, pi
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from PIL import Image

from research.corrector.run import sha
from research.corrector_cross_window_spacetime.archive import verify_prefix
from research.corrector_cross_window_spacetime.interventions import donor_pairs
from research.corrector_cross_window_spacetime.protocol import VALIDATION
from research.corrector_residual_feedback.data import guard
from research.corrector_residual_feedback.fit import state_digest
from research.corrector_spacetime_optimization.fit import config_hash
from research.corrector_spacetime_validation.fit import atomic_json
from research.corrector_transfer_diagnosis.candidates import catalog
from research.corrector_transfer_diagnosis.development import keyed_table
from research.corrector_window_study.data import read_json

from .loss import weights_for
from .protocol import ANCHORED, CHECKPOINTS, OUT, PRESSURE, OBJECTIVES, PREVIOUS, PROBES, ROOT, grid, window_plan

BASE_FILES=("reachability.csv","boundary_bias.csv","boundary_statistics.csv","boundary_calibration.json",
            "gradient_diagnostics.csv","fitted_gradient_diagnostics.csv","development_ranking.csv","selections.json","training.csv",
            "training_cost.csv","reuse_audit.json","exploration_log.md","loss_verification.json",
            "pressure_training_lineage.json")
SCORED_FILES=("structure_boundary_matrix.csv","loss_ablation.csv","interactions.csv","scores.csv","leads.csv",
              "trajectories.csv","regimes.csv","channels.csv","contrasts.csv","holdout_results.csv",
              "inference_cost.csv","boundary_matching.csv","positive_gain_coverage.csv","verification.json","DECISION_REPORT.md")
SCOPES=dict(development=24,development_extended=492,historical_test=24,period=96,period_new=48,
            period_extended=168,historical_unique=264,holdout_upper=72,holdout_lower=90)


def read(name, directory=OUT):
    with (directory/f"{name}.csv").open(newline="") as handle:
        return list(DictReader(handle))


def model_set(scope, choice):
    return set(grid()) if scope=="main" else {
        "R-local_MSE","R-local_J4","R-endpoint_MSE","R-endpoint_J4",choice}


def origin(record):
    return record.get("config", record.get("origin_config"))


def audit_selection(choices, records, scores=None):
    registered=grid()
    ranks={}
    for row in read("development_ranking"):
        scope, arm, step = row["scope"], row["arm"], int(row["step"])
        key=scope,arm,step
        assert key not in ranks
        record=records[arm]
        expected={r["step"]:r["sha256"] for r in record["training"]}
        assert row["checkpoint_sha256"]==expected[step]
        row=dict(row,step=step,mse=float(row["mse"]),history_slots=int(row["history_slots"]),
                 active_terms=int(row["active_terms"]),mse_prefix=row["mse_prefix"]=="True")
        assert isfinite(row["mse"]) and row["mse"]>=0
        assert row["active_terms"]==len(origin(record)["weights"])
        assert row["history_slots"]=={"CR0":0,"R-local":1,"R-endpoint":2}[registered[arm]["branch"]]
        assert row["mse_prefix"]==(step<=1000 and registered[arm]["objective"]!="MSE")
        ranks[key]=row
    assert set(ranks)=={(scope,arm,step) for scope in ("original","extended")
                       for arm in registered for step in CHECKPOINTS[1:]}

    def best(scope, *, arms=registered, steps=CHECKPOINTS[1:]):
        values=(ranks[scope,arm,step] for arm in arms for step in steps)
        return min(values,key=lambda r:(r["mse"],r["history_slots"],r["active_terms"],r["step"],r["arm"]))

    assert choices["extended"]==best("extended",steps=(6000,))
    assert choices["original"]==best("original",steps=(6000,))
    assert choices["early_checkpoint"]==best("extended")
    boundary=(f"R-endpoint_{x}" for x in OBJECTIVES if x not in ("MSE","J4"))
    assert choices["pressure"]==best("extended",arms=boundary,steps=(6000,))
    assert choices["model_checkpoint"]=={arm:best("extended",arms=(arm,))["step"] for arm in registered}
    if scores is not None:
        for ranking_scope, score_scope in (("extended","development_extended"),("original","development")):
            for arm in registered:
                for policy,step in (("fixed",6000),("selected",choices["model_checkpoint"][arm])):
                    measured=float(scores[score_scope,policy,arm]["mse"])
                    assert abs(measured-ranks[ranking_scope,arm,step]["mse"])<1e-15
    return len(ranks)


def pressure_lineage(groups):
    source=VALIDATION/"outer_split_manifest.json"
    prior=read_json(VALIDATION/"artifact_audit.json")
    assert prior["passed"] and prior["files"][source.name]==sha(source)
    splits=read_json(source)
    train=read_json(OUT/"triplet_manifest.json")["train"]["cases"]
    by_scope={}
    for scope,re in PRESSURE.items():
        plan=splits[scope]
        active,held=plan["active"],plan["held"]
        assert len(active)==len(set(active)) and len(held)==len(set(held))
        assert set(active).isdisjoint(held) and set(active).union(held)==set(range(len(train)))
        held_files={train[i]["file"] for i in held}
        assert held_files==set(plan["held_files"])
        assert {train[i]["re"] for i in held}=={re}
        assert all(train[i]["re"]!=re and train[i]["file"] not in held_files for i in active)
        configs=[origin(record) for record in groups[scope].values()]
        schedules={r.get("schedule",r.get("schedule_sha256")) for r in configs}
        scales={r["scale"] for r in configs}
        assert len(schedules)==len(scales)==1 and None not in schedules
        by_scope[scope]=dict(re=re,active=active,held=held,held_files=sorted(held_files),
                             scale=next(iter(scales)),schedule_sha256=next(iter(schedules)))
    return dict(inherited_split_sha256=sha(source),scopes=by_scope)


def fitted_gradient_diagnostics(study, models):
    from research.corrector_residual_feedback.run import references
    from .diagnostics import probe_gradients
    from .experiment import load
    from .model import features
    from .protocol import STRUCTURES

    train=study.get("train")[0]
    history,inputs=features(train,study,study.scale)
    initial=references()[2]
    cal=read_json(OUT/"boundary_calibration.json")["terms"]
    terms={"legacy":("RV","RA"),"weak-RV":("RV",),"weak-RA":("RA",),"FLOW-A":("FLOW-A",)}
    rows=[]
    for branch in STRUCTURES:
        for tag,items in terms.items():
            arm=f"{branch}_{tag}"
            for step in (2000,4000,6000):
                head=load(models[arm],step,train.p.device,initial)
                table=probe_gradients(head,train,inputs[branch],history,study.scale,study.schedule)
                for r in table:
                    term=r["term"]
                    if term in items:
                        mu=1. if tag=="legacy" else cal[term]["mu"]
                        rows.append(dict(arm=arm,step=step,mu=mu,
                                         output_ratio=mu*r["output_first2"]/r["output_mse_first2"],
                                         parameter_ratio=mu*r["parameter"]/r["parameter_mse"],**r))
    assert len(rows)==2*3*8*5
    assert all(isfinite(r[k]) for r in rows for k in ("output_ratio","parameter_ratio","parameter_cosine"))
    keyed_table(OUT/"fitted_gradient_diagnostics.csv",rows)


def freeze(study, groups, choices):
    from .math_audit import verify
    atomic_json(OUT/"loss_verification.json",verify())
    audit_calibration()
    audit_selection(choices,groups["main"])
    atomic_json(OUT/"pressure_training_lineage.json",pressure_lineage(groups))
    fitted_gradient_diagnostics(study,groups["main"])
    assert set(groups)=={"main",*PRESSURE}
    assert read_json(OUT/"selections.json")==choices
    training, costs, signed, counts = [], [], {}, Counter()
    reused={scope:{} for scope in groups}
    previous=read_json(PREVIOUS/"artifact_audit.json")
    assert previous["passed"] and previous["freeze_sha256"]==sha(PREVIOUS/"FROZEN.json")

    def bind(rows, prior=False):
        for item in rows:
            path,digest=item["path"],item["sha256"]
            assert sha(ROOT/path)==digest
            if prior:
                assert previous["checkpoints"][path]==digest
            assert signed.setdefault(path,digest)==digest

    for scope, models in groups.items():
        assert set(models)==model_set(scope,choices["pressure"]["arm"])
        for arm, record in models.items():
            config=origin(record)
            old=record["reused"]
            name="main" if scope=="main" else "pressure"
            counts[("reused_" if old else "new_")+name]+=1
            rows=record["training"]
            assert [r["step"] for r in rows]==list(CHECKPOINTS)
            bind(rows+record.get("states",[]),old)
            prefix=config.get("shared")
            if prefix:
                bind([prefix])
            training.extend(dict(r,scope=scope,arm=arm,reused=old) for r in rows)
            costs.append(dict(scope=scope,arm=arm,reused=old,first_step=config["first"],final_step=6000,
                              optimizer_updates=0 if old else 6000-config["first"],
                              elapsed_seconds=0. if old else record["elapsed_seconds"],
                              archived_elapsed_seconds=record["elapsed_seconds"]))
            if old:
                reused[scope][arm]=dict(archive_arm=record["archive_arm"],
                                        fits_manifest_sha256=sha(PREVIOUS/f"fits_{scope}.json"),
                                        final_sha256=rows[-1]["sha256"],
                                        checked=("feature hash","schedule","weights","scale","seed","checkpoint digests"))
    assert dict(counts)==dict(new_main=18,reused_main=4,new_pressure=6,reused_pressure=4)
    account=dict(counts,optional=0,technical_recovery=0,additional_prefixes=0,failed_fits=0,new_teachers=0)
    keyed_table(OUT/"training.csv",training)
    keyed_table(OUT/"training_cost.csv",costs)
    prior_main=read_json(PREVIOUS/"fits_main.json")["models"]
    direct={name:prior_main[alias] for name,alias in
            (("CR-RP_old_J4","CR-RP-F1111"),("CR0_MSE","CR0-MSE"))}
    for record in direct.values():
        bind(record["training"],True)
    refs,cert=catalog(read_json(ANCHORED/"FROZEN.json"))
    signed.update(cert["checkpoints"])
    atomic_json(OUT/"reuse_audit.json",dict(previous_freeze=previous["freeze_sha256"],
                                         reused=reused,counts=account,
                                         direct_references={k:v["training"][-1]["sha256"] for k,v in direct.items()}))
    fixed={r["arm"]:float(r["mse"]) for r in read("development_ranking")
           if r["scope"]=="extended" and r["step"]=="6000"}
    delta=fixed["R-endpoint_J4"]-choices["pressure"]["mse"]
    endpoint_gain=fixed["R-local_MSE"]-fixed["R-endpoint_MSE"]
    (OUT/"exploration_log.md").write_text(
        "# 开发侧探索记录\n\n"
        f"末端通路的 MSE 对照在扩展开发集上的整窗物理 MSE 差为 {endpoint_gain:+.9g}。"
        f"端点 J4 相对最佳端点边界配置的下降量为 {delta:+.9g}。"
        f"工况登记配置为 `{choices['pressure']['arm']}`，使用同一边界系数和第 6000 步。\n\n"
        "强度敏感性、空间权重缩放、错配训练及仅末帧结构的额外训练均为尚未执行。"
        "验证范围采用完整登记矩阵。逐项必要性结论限于无边界消融，"
        "推理历史干预只用于诊断敏感性。\n",encoding="utf-8")
    names=set(BASE_FILES)|set(read_json(OUT/"REGISTRATION.json"))
    names.update(("REGISTRATION.json",*(f"fits_{scope}.json" for scope in groups)))
    names.update(str(p.relative_to(OUT)) for p in (OUT/"fits").glob("*.json"))
    for name in ("triplet_manifest.json","native_train.json","native_development.json",
                 "native_releases_development_extended.json"):
        if (OUT/name).is_file():
            names.add(name)
    source={str(p.relative_to(ROOT)):sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
    result=dict(bindings={k:sha(OUT/k) for k in names},source=source,checkpoints=signed,
                selections=choices,training_count=account,references=refs,direct_references=direct,
                reference_certificate=cert,prior_test_manifest_blob=study.prior["prior_test_manifest_blob"])
    atomic_json(OUT/"FROZEN.json",result)
    print("FROZEN",sha(OUT/"FROZEN.json"),choices["extended"],account,flush=True)
    return guard(OUT)


def audit_new_fit(record, parent):
    config=record["config"]
    rows=record["training"]
    assert [r["step"] for r in rows]==list(CHECKPOINTS)
    assert all(sha(ROOT/r["path"])==r["sha256"] for r in (*rows,*record["states"]))
    assert config_hash(config)==record["config_hash"]
    assert (config["terminal"],config["width"],config["clip"],config["batch"],config["layout"])==(6000,32,1.,8,"NCDHW")
    prefix=config["shared"]
    if prefix:
        assert config["first"]==1000 and prefix["training"]==parent["training"][:7]==rows[:7]
        state=verify_prefix(ROOT/prefix["path"],1000,rows[6],config["schedule"])
        assert state["sha256"]==prefix["sha256"]
    else:
        assert config["first"]==0
        start=torch.load(ROOT/rows[0]["path"],map_location="cpu",weights_only=True)
        assert not torch.count_nonzero(start["4.weight"]) and not torch.count_nonzero(start["4.bias"])
    states=record["states"]
    assert [v["step"] for v in states]==[r["step"] for r in rows if not prefix or r["step"]>1000]
    by_step={r["step"]:r for r in rows}
    for v in states:
        step=v["step"]
        stored=torch.load(ROOT/v["path"],map_location="cpu",weights_only=False)
        model=torch.load(ROOT/by_step[step]["path"],map_location="cpu",weights_only=True)
        assert stored["config_hash"]==record["config_hash"] and stored["schedule_sha256"]==config["schedule"]
        assert step==stored["step"]==stored["scheduler"]["last_epoch"]
        assert set(stored["rng"])=={"python","numpy","torch","cuda"}
        scheduler=stored["scheduler"]
        optim=stored["optimizer"]
        parameter_group,=optim["param_groups"]
        assert parameter_group["betas"]==(.9,.999) and parameter_group["weight_decay"]==config["weight_decay"]
        assert scheduler["T_max"]==config["updates"]-1 and scheduler["eta_min"]==config["lr_end"]
        lr=parameter_group["lr"]
        expected_lr=config["lr_end"]+(config["lr"]-config["lr_end"])*(1+cos(pi*step/scheduler["T_max"]))/2
        assert lr==by_step[step]["lr"]==scheduler["_last_lr"][0] and abs(lr-expected_lr)<1e-14
        optimizer=optim["state"]
        assert {int(item["step"]) for item in optimizer.values()}==({step} if step else set())
        assert all(torch.isfinite(tensor).all() for tensor in model.values())
        assert state_digest(stored["model"])==state_digest(model)
        assert all(torch.isfinite(item[k]).all() for item in optimizer.values() for k in ("exp_avg","exp_avg_sq"))
        if step:
            cur=by_step[step]
            assert all(isfinite(cur[k]) for k in ("total","mse","gradient_norm","gradient_after_clip",*config["weights"]))
            assert 0<=cur["clip_frequency"]<=1 and 0<=cur["gradient_after_clip"]<=1
    return len(states)


def audit_calibration():
    plan=read_json(OUT/"experiment_plan.json")["calibration"]
    cal=read_json(OUT/"boundary_calibration.json")
    assert (cal["scope"],cal["step"],cal["rho"],cal["probes"])==("train",1000,plan["rho"],list(PROBES))
    assert set(cal["terms"])=={"RV","RA","FLOW-A"}
    rows=read("gradient_diagnostics")
    training=[r for r in rows if (r["branch"],r["step"])==("R-local","1000")]
    assert len(rows)==2*2*4*len(PROBES) and len(training)==4*len(PROBES)
    lower,upper=plan["limits"]
    for term,r in cal["terms"].items():
        samples=[p for p in training if p["term"]==term]
        assert tuple(int(p["probe"]) for p in samples)==PROBES
        gm=mean(float(p["output_mse_first2"]) for p in samples)
        gb=mean(float(p["output_first2"]) for p in samples)
        raw=plan["rho"]*gm/(gb+plan["epsilon"])
        expected=min(upper,max(lower,raw)) if gb>plan["epsilon"] else lower
        assert abs(expected-r["mu"])<1e-14 and r["bounded"]==(r["mu"]!=r["raw"])
        assert abs(gm-r["output_mse_first2"])<1e-15 and abs(gb-r["output_boundary_first2"])<1e-15
        assert abs(raw-r["raw"])<1e-14
        assert abs(r["legacy_ratio"]-gb/gm)<1e-12
        assert abs(r["calibrated_ratio"]-r["mu"]*gb/gm)<1e-12
        assert r["bounded"] or abs(r["calibrated_ratio"]-cal["rho"])<1e-5
    return {key:r["mu"] for key,r in cal["terms"].items()}


def audit_fits(frozen):
    mu=audit_calibration()
    counts=Counter()
    for scope in ("main",*PRESSURE):
        records=read_json(OUT/f"fits_{scope}.json")["models"]
        assert set(records)==model_set(scope,frozen["selections"]["pressure"]["arm"])
        for arm, record in records.items():
            config=origin(record)
            spec=grid()[arm]
            assert record["specification"]==spec and config["weights"]==weights_for(spec,mu)
            assert (config["seed"],config["updates"])==(42,6000)
            old=record["reused"]
            counts[("reused_" if old else "new_")+("main" if scope=="main" else "pressure")]+=1
            rows=record["training"]
            assert [r["step"] for r in rows]==list(CHECKPOINTS)
            if old:
                continue
            parent_name=spec["branch"]+"_MSE"
            parent=records.get(parent_name,frozen["direct_references"].get(parent_name))
            counts["complete_states"]+=audit_new_fit(record,parent)
    assert all(counts[k]==frozen["training_count"][k] for k in ("reused_main","reused_pressure","new_main","new_pressure"))
    return dict(counts)


def replay_scores(scores):
    prior_audit=read_json(PREVIOUS/"artifact_audit.json")
    assert prior_audit["passed"] and sha(PREVIOUS/"scores.csv")==prior_audit["files"]["scores.csv"]
    prior={(r["split"],r["arm"]):r for r in read("scores",PREVIOUS) if r["policy"]=="fixed"}
    mapping={"R-local_MSE":"CR-R-F0000","R-local_J4":"CR-R-F1111",
             "R-local_legacy":"CR-R-J4-cross-add","CR0_J4":"CR0-J4-in",
             "CR-RP_old_J4":"CR-RP-F1111","CR0_MSE":"CR0-MSE","B_old":"B",
             "Native":"Native","S3":"S3"}
    differences=[]
    for r in scores:
        arm=mapping.get(r["arm"])
        if r["policy"]!="fixed" or not arm:
            continue
        old=prior.get((r["split"],arm))
        if old is None:
            continue
        assert int(r["windows"])==int(old["windows"])
        differences.append(abs(float(r["mse"])-float(old["mse"])))
    assert len(differences)>=40 and max(differences)<2e-10
    return dict(cells=len(differences),maximum_absolute_mse_difference=max(differences))


def audit_comparisons(scores, leads):
    tracks=defaultdict(dict)
    for r in read("trajectories"):
        key=r["split"],r["policy"],r["arm"]
        assert r["trajectory"] not in tracks[key]
        tracks[key][r["trajectory"]]=float(r["mse"])
    assert set(tracks)==set(scores)
    for key, vals in tracks.items():
        assert len(vals)==int(scores[key]["tracks"])
        assert abs(mean(vals.values())-float(scores[key]["mse"]))<1e-15

    samples={}
    def vectors(split,policy,names):
        cells=[tracks[split,policy,name] for name in names]
        keys=sorted(cells[0])
        assert all(set(keys)==set(x) for x in cells)
        return [np.array([x[k] for k in keys]) for x in cells]

    def bootstrap(n):
        if n not in samples:
            samples[n]=np.random.default_rng(42).integers(n,size=(10000,n))
        return samples[n]

    def audit_delta(r,delta):
        n=len(delta)
        assert int(r["tracks"])==n and int(r["improved"])==int((delta>0).sum())
        assert abs(float(r["gain"])-delta.mean())<1e-15
        low,high=np.quantile(delta[bootstrap(n)].mean(1),[.025,.975])
        assert abs(float(r["lower"])-low)<1e-15 and abs(float(r["upper"])-high)<1e-15

    contrasts=read("contrasts")
    keys={}
    for r in contrasts:
        split,policy,endpoint,arm,control=(r[k] for k in ("split","policy","endpoint","arm","control"))
        key=split,policy,endpoint,arm,control
        assert key not in keys
        keys[key]=set()
        a,b=vectors(split,policy,(arm,control))
        audit_delta(r,b-a)
        assert abs(float(r["pct"])-100*(1-a.mean()/b.mean()))<1e-11
        ix=bootstrap(len(a))
        low,high=np.quantile(100*(1-a[ix].mean(1)/b[ix].mean(1)),[.025,.975])
        assert abs(float(r["lower_pct"])-low)<1e-11 and abs(float(r["upper_pct"])-high)<1e-11

    for r in read("lead_contrasts"):
        split,policy,endpoint,arm,control=(r[k] for k in ("split","policy","endpoint","arm","control"))
        key=split,policy,endpoint,arm,control
        k=int(r["lead"])
        assert k not in keys[key]
        keys[key].add(k)
        a,b=leads[split,policy,arm][k],leads[split,policy,control][k]
        assert abs(float(r["gain"])-(b-a))<1e-15
        assert abs(float(r["pct"])-100*(1-a/b))<1e-11
    assert all(v==set(range(1,21)) for v in keys.values())

    interactions=read("interactions")
    combinations=defaultdict(set)
    for r in interactions:
        split,policy,boundary=(r[k] for k in ("split","policy","boundary"))
        k=int(r["lead"]) if r["lead"] else None
        key=split,policy,boundary
        assert k not in combinations[key]
        combinations[key].add(k)
        names=("R-local_J4",f"R-local_{boundary}","R-endpoint_J4",f"R-endpoint_{boundary}")
        if k is None:
            a,b,c,d=vectors(split,policy,names)
            local,end=a-b,c-d
            audit_delta(r,end-local)
            local,end=local.mean(),end.mean()
        else:
            a,b,c,d=(leads[split,policy,arm][k] for arm in names)
            local,end=a-b,c-d
        assert abs(float(r["local_gain"])-local)<1e-15
        assert abs(float(r["endpoint_gain"])-end)<1e-15
        assert abs(float(r["gain"])-(end-local))<1e-15
    assert all(v=={None,*range(1,21)} for v in combinations.values())
    return dict(paired_contrasts=len(contrasts),interactions=len(interactions))


def audit_metrics(proof,frozen):
    choices=frozen["selections"]
    scores={(r["split"],r["policy"],r["arm"]):r for r in read("scores")}
    leads=defaultdict(dict)
    for r in read("leads"):
        key=r["split"],r["policy"],r["arm"]
        lead=int(r["lead"])
        assert lead not in leads[key]
        assert abs(float(r["G"])-(2*float(r["C"])-float(r["U"])))<1e-15
        leads[key][lead]=float(r["mse"])
    assert set(leads)==set(scores) and len(scores)==proof["scores"]
    assert proof["previous_replay"]==replay_scores(list(scores.values()))
    cover=read("positive_gain_coverage")
    assert len(cover)==len(scores)
    assert all(0<=int(r["positive_windows"])<=int(r["windows"]) and
               0<=int(r["positive_tracks"])<=int(r["tracks"]) for r in cover)
    assert sum(map(len,leads.values()))==proof["leads"]==20*len(scores)
    for key,r in scores.items():
        assert set(leads[key])==set(range(1,21))
        assert abs(mean(leads[key].values())-float(r["mse"]))<1e-15
        assert abs(float(r["native_mse"])-float(r["mse"])-float(r["G"]))<1e-15
        assert int(r["windows"])==SCOPES[key[0]]
    comparisons=audit_comparisons(scores,leads)
    by_boundary=defaultdict(dict)
    for r in read("boundary_matching"):
        if r["cohort"]!="all" or r["channel"]!="all":
            continue
        key=r["split"],r["policy"],r["arm"]
        term=r["structure"]
        assert term not in by_boundary[key]
        by_boundary[key][term]=float(r["matching_mse"])
    assert set(by_boundary)==set(scores)
    for key, terms in by_boundary.items():
        assert len(terms)==8
        assert all(abs(terms[t]-leads[key][1])<1e-15 for t in
                   ("boundary_first","boundary_second_1","flow_boundary","flow_boundary_second_1"))
        assert abs(terms["flow_boundary_second_2"]-terms["boundary_second_2"])<1e-15
    for scope in SCOPES:
        holdout=scope.startswith("holdout_")
        for arm in model_set(scope.split("_",1)[1] if holdout else "main",choices["pressure"]["arm"]):
            assert int(scores[scope,"fixed",arm]["step"])==6000
            if not holdout:
                assert int(scores[scope,"selected",arm]["step"])==choices["model_checkpoint"][arm]

    independent={(r["split"],r["policy"],r["arm"]):r for r in proof["numpy"]}
    for key, r in independent.items():
        assert r["future_target_invariant"] and int(scores[key]["step"])==r["step"]
        assert abs(float(scores[key]["mse"])-r["numpy_mse"])<1e-15
    for scope in SCOPES:
        if scope.startswith("holdout_"):
            assert (scope,"fixed",choices["pressure"]["arm"]) in independent
            continue
        for policy, kind in (("fixed","extended"),("selected","early_checkpoint")):
            chosen=choices[kind]
            assert independent[scope,policy,chosen["arm"]]["sha256"]==chosen["checkpoint_sha256"]

    for row in proof["runtime"]["traces"]:
        assert row["labels"]==[99,66,33,0]*(2 if row["phase"]=="recompute" else 1)
    selection_rows=audit_selection(choices,read_json(OUT/"fits_main.json")["models"],scores)
    pairs=0
    plan=window_plan()
    train=plan["train"]
    intervention_scopes={"train","development_extended","period_extended"}
    assert {r["scope"] for r in proof["interventions"]}==intervention_scopes
    assert len(proof["interventions"])==len(intervention_scopes)
    intervention_arms={"R-local_J4","R-endpoint_J4","R-endpoint_MSE",choices["extended"]["arm"]}
    intervention_arms={arm for arm in intervention_arms if grid()[arm]["branch"]!="CR0"}
    for row in proof["interventions"]:
        data=plan[row["scope"]]
        delivery=[dict(target=data[i]["file"],target_start=data[i]["start"],
                       donor=train[j]["file"],donor_start=train[j]["start"])
                  for i,j in donor_pairs(data,train)]
        assert row["windows"]==len(data) and row["pairs"]==delivery
        variants=read(f"history_interventions_{row['scope']}")
        expected={"correct","reverse","mask_last1","mask_last2"}
        if row["matched"]:
            expected.add("same-Re-other-track")
        by_arm=defaultdict(lambda:defaultdict(set))
        for r in variants:
            assert int(r["lead"]) not in by_arm[r["arm"]][r["intervention"]]
            by_arm[r["arm"]][r["intervention"]].add(int(r["lead"]))
            assert int(r["windows"])==row["matched" if r["intervention"]=="same-Re-other-track" else "windows"]
        assert set(by_arm)==intervention_arms
        assert all(set(a)==expected and all(v==set(range(1,21)) for v in a.values()) for a in by_arm.values())
        assert len(row["pairs"])==row["matched"]
        pairs+=row["matched"]
    assert pairs>0
    reach=read("reachability")
    assert len(reach)==1600
    assert len({(r["branch"],r["step"],r["history_lead"],r["target_lead"]) for r in reach})==1600
    for r in reach:
        if int(r["history_lead"])>=19 and int(r["target_lead"])<=2:
            response=(float(r["gradient_rms"]),float(r["delta_rms"]))
            assert min(response)>0 if r["branch"]=="R-endpoint" else response==(0.,0.)
    return dict(cells=len(scores),lead_cells=proof["leads"],numpy_cells=len(independent),donor_pairs=pairs,
                development_ranking_rows=selection_rows,**comparisons)


@torch.inference_mode(False)
def deliver(frozen):
    from .math_audit import verify
    from .report import draw_figures, write_report
    assert guard(OUT)==frozen
    proof=read_json(OUT/"verification.json")
    assert proof["freeze_sha256"]==sha(OUT/"FROZEN.json")
    assert proof["direct_recovery"]["zero_is_native"] and proof["direct_recovery"]["oracle_error"]<1e-15
    assert read_json(OUT/"loss_verification.json")==verify()
    assert all(sha(ROOT/k)==v for key in ("source","checkpoints") for k,v in frozen[key].items())
    fit_results=audit_fits(frozen)
    pressure_groups={scope:read_json(OUT/f"fits_{scope}.json")["models"] for scope in PRESSURE}
    assert read_json(OUT/"pressure_training_lineage.json")==pressure_lineage(pressure_groups)
    metric_results=audit_metrics(proof,frozen)
    write_report(frozen)
    figures=draw_figures(frozen)
    assert len(figures)==12
    for file in figures:
        with Image.open(file) as image:
            assert min(image.size)>=400
            image.verify()
    assert all((OUT/name).is_file() for name in (*BASE_FILES,*SCORED_FILES))
    assert sum(line.startswith("## ") and line[3:4].isdigit() for line in
               (OUT/"DECISION_REPORT.md").read_text(encoding="utf-8").splitlines())==12
    files={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob("*")
           if p.is_file() and p.suffix in (".json",".csv",".md") and p.name!="artifact_audit.json"}
    result=dict(passed=True,freeze_sha256=proof["freeze_sha256"],counts=frozen["training_count"],
                checks=fit_results,scores=metric_results,files=files,source_files=frozen["source"],
                checkpoints=frozen["checkpoints"],figures={p.name:sha(p) for p in figures})
    atomic_json(OUT/"artifact_audit.json",result)
    print("AUDIT COMPLETE",sha(OUT/"artifact_audit.json"),fit_results,metric_results,flush=True)
