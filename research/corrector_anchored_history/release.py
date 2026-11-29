"""Audit identity, statistics and release outputs before signing the result files."""
from collections import Counter, defaultdict
from math import isfinite, sqrt
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

from research.corrector.run import sha
from research.corrector_incremental_structure.audit import verify_state
from research.corrector_residual_feedback.data import guard
from research.corrector_residual_feedback.fit import state_digest
from research.corrector_residual_optimization.fit import shared_plan
from research.corrector_simple_baseline.fit import table
from research.corrector_simple_baseline.measure import groups
from research.corrector_spacetime_optimization.fit import config_hash
from research.corrector_spacetime_validation.fit import atomic_json
from research.corrector_window_study.data import ROOT, read_json, tensor_sha

from .diagnostics import fields
from .publication import audit_publication
from .run import PRIOR
from .validation import read_rows


def audit_lineage(out, frozen):
    source=read_json(out/"reference_plan.json")["scopes"]
    lineage=read_json(out/"reference_lineage.json")
    assert set(source)==set(lineage)
    for scope,planned in source.items():
        group=lineage[scope]
        train=group["training"]
        assert train["normalization"]["training_files"]==planned["active"]
        excluded=set(planned["holdout"])
        assert set(train["training"]).isdisjoint(excluded)
        for fold,entry in enumerate(planned["folds"]):
            proof=train["folds"][str(fold)]
            hold=set(entry["held"])|excluded
            assert proof["held"]==entry["held"] and set(proof["excluded"])==hold
            assert proof["norm"]["training_files"]==proof["files"]==entry["training"]
            assert len(proof["windows"])>0 and {x[0] for x in proof["windows"]}==set(entry["held"])
            entries={r["config"]["name"]:r for r in group["s3"].values()}
            parent=entries[proof["full_s3"]]
            assert parent["final"]["sha256"]==proof["s3_sha256"]
            origin=parent["config"]["origin"]
            assert origin["normalization"]["training_files"]==origin["files"]==entry["training"]
            assert set(origin["excluded"])==hold
            i0=group["i0"][proof["i0"]]
            assert i0["config"]["model"]["aux_after"]==1000
            assert i0["final"]["sha256"]==proof["i0_sha256"]
            dependencies=i0["config"]["inputs"]["nested_reference"]
            assert dependencies["parents"]==proof["parents"]
            assert dependencies["files"]==proof["files"] and dependencies["excluded"]==proof["excluded"]
            assert dependencies["normalization"]==proof["norm"] and dependencies["schedule"]==proof["schedule"]
            for marked,inner in zip(proof["parents"],entry["inner"]):
                origin=entries[marked["s3"]]["config"]["origin"]
                assert marked["predicted"]==inner
                assert set(origin["excluded"])==hold|set(inner)
                assert set(origin["files"]).isdisjoint(hold|set(inner))
                assert origin["normalization"]["training_files"]==origin["files"]
                assert set(origin["files"])|set(inner)==set(entry["training"])
        if scope!="main":
            evaluation=group["evaluation"]
            assert evaluation["excluded"]==planned["holdout"]
            assert evaluation["training"]==evaluation["norm"]["training_files"]==planned["active"]
            assert sha(ROOT/evaluation["s3_checkpoint"])==evaluation["s3_sha256"]
            complete=group["i0"][evaluation["reference_i0"]]
            assert complete["final"]["sha256"]==evaluation["i0_sha256"]
            dependencies=complete["config"]["inputs"]["nested_reference"]
            assert dependencies["parents"]==train["folds"] and dependencies["normalization"]==evaluation["norm"]
            assert dependencies["files"]==evaluation["training"] and dependencies["excluded"]==evaluation["excluded"]
    assert guard(out)==frozen
    return lineage


def audit_donors(out, frozen, lineage):
    source=read_json(out/"triplet_manifest.json")["train"]["cases"]
    manifest=read_json(out/"donor_manifest.json")
    verified={}
    for scope,record in manifest.items():
        view=lineage[scope]["training"]
        files=set(view["training"])
        cases=[c for c in source if c["file"] in files]
        fold={f:int(k) for k,v in view["folds"].items() for f in v["held"]}
        path=out/record["path"]
        slots=torch.load(path,map_location="cpu",weights_only=True)
        schedule=shared_plan(SimpleNamespace(cases=cases))
        assert slots.shape==schedule.shape==(6000,8)
        assert sha(path)==record["sha256"] and tensor_sha(slots)==record["tensor_sha256"]
        assert tensor_sha(schedule)==record["schedule"]
        rows=read_rows(out/f"donor_{scope}.csv")
        counts=Counter(zip(schedule.flatten().tolist(),slots.flatten().tolist()))
        assert {(int(r["recipient"]),int(r["donor"])):int(r["uses"]) for r in rows}==dict(counts)
        alternatives=defaultdict(list)
        for i,c in enumerate(cases):
            alternatives[c["re"],fold[c["file"]]].append(i)
        closest={}
        for i,c in enumerate(cases):
            distance=[abs(c["start"]-cases[j]["start"]) for j in alternatives[c["re"],fold[c["file"]]]
                      if c["file"]!=cases[j]["file"]]
            closest[i]=min(distance) if distance else None
        for (i,j),n in counts.items():
            c,d=cases[i],cases[j]
            assert c["re"]==d["re"] and fold[c["file"]]==fold[d["file"]]
            if closest[i] is None:
                assert i==j
            else:
                assert c["file"]!=d["file"] and abs(c["start"]-d["start"])<=closest[i]+20
        records=frozen["models"] if scope=="main" else {**lineage[scope]["models"],**lineage[scope]["prefixes"]}
        paired=[]
        common=("inputs","scale","model","schedule","prefix_schedule","basis","seed","updates","batch",
                "steps","first","lr","lr_end","weight_decay","clip","layout","end_step")
        for name,model in records.items():
            if "_shuffle_" not in name:
                continue
            control=name.replace("_shuffle_matched_","_").replace("_shuffle_","_")
            shuffled,correct=model["config"],records[control]["config"]
            assert all(shuffled.get(key)==correct.get(key) for key in common)
            assert correct.get("donor_batch_sha256") is None
            if "_shuffle_matched_" not in name:
                assert shuffled["donor_batch_sha256"]==record["tensor_sha256"]
            paired.append(dict(correct=control,shuffled=name))
        assert sum(n for (i,j),n in counts.items() if i!=j)==record["moved"]
        verified[scope]=dict(assignments=record["assignments"],moved=record["moved"],
                             unmatched=len(record["unmatched"]),paired_configurations=paired)
        if scope=="main" and frozen["exploratory"]:
            entry=read_json(out/"matched_donor_manifest.json")
            path=out/entry["path"]
            matched=torch.load(path,map_location="cpu",weights_only=True)
            assert sha(path)==entry["sha256"] and tensor_sha(matched)==entry["tensor_sha256"]
            assert matched.shape==schedule.shape and tensor_sha(schedule)==entry["schedule"]
            assert torch.equal(matched==schedule,slots==schedule)
            assigned=Counter(zip(schedule.flatten().tolist(),matched.flatten().tolist()))
            rows=read_rows(out/"donor_matched.csv")
            assert {(int(r["recipient"]),int(r["donor"])):int(r["uses"]) for r in rows}==dict(assigned)
            for i,j in assigned:
                c,d=cases[i],cases[j]
                assert c["re"]==d["re"] and fold[c["file"]]==fold[d["file"]]
                if closest[i] is None:
                    assert i==j
                else:
                    assert c["file"]!=d["file"] and abs(c["start"]-d["start"])<=closest[i]+20
            for name in frozen["exploratory"]:
                assert records[name]["config"]["donor_batch_sha256"]==entry["tensor_sha256"]
            assert entry["matched_distance"]<entry["main_distance"] and entry["moved"]==record["moved"]
            verified["matched_exploration"]=entry
    return verified


def ledger(out, frozen, lineage):
    saved={}
    tagged={r["config"]["name"]:r for r in frozen["models"].values()}
    for scope,item in lineage.items():
        for key in ("i0","s3","models","prefixes"):
            for record in item.get(key,{}).values():
                tagged[record["config"]["name"]]=record
    assert len(tagged)==sum(frozen["training_cost"].values())
    rows,costs=[],[]
    for name,record in tagged.items():
        cfg=record["config"]
        assert record["config_hash"]==config_hash(cfg) and cfg["seed"]==42 and cfg["layout"]=="NCDHW"
        assert (cfg["lr"],cfg["lr_end"],cfg["batch"],cfg["clip"],cfg["weight_decay"])==(.001,1e-6,8,1.,1e-5)
        terminal=cfg.get("end_step",6000)
        states=record["states"]
        assert [r["step"] for r in states]==[s for s in cfg["steps"] if s<=terminal]
        for row,state in zip(record["training"],states):
            checkpoint,snapshot=out/row["checkpoint"],out/state["path"]
            for key,digest in ((checkpoint,row["sha256"]),(snapshot,state["sha256"])):
                assert sha(key)==digest
                saved[str(key.relative_to(ROOT))]=digest
            assert row["step"]==state["step"] and isfinite(row["train_mse"])
            if row["step"]:
                assert all(isfinite(row[key]) for key in ("loss","gradient_norm" if cfg.get("archive_states") else "grad"))
            if cfg.get("archive_states"):
                archive=torch.load(snapshot,map_location="cpu",weights_only=False)
                assert archive["config_hash"]==record["config_hash"] and archive["schedule_sha256"]==cfg["schedule"]
                assert archive["step"]==row["step"]==archive["scheduler"]["last_epoch"]
                assert {int(v["step"]) for v in archive["optimizer"]["state"].values()}==({row["step"]} if row["step"] else set())
                assert state_digest(archive["model"])==state_digest(torch.load(checkpoint,map_location="cpu",weights_only=True))
            elif not state.get("borrowed"):
                verify_state(out,cfg,state,checkpoint)
            rows.append(dict(row,arm=name,config_hash=record["config_hash"]))
        if cfg["first"]:
            assert name.endswith("_EN")
            base=name[:-3]+"_MSE"
            shared=tagged.get(base) or tagged[base+"_prefix"]
            last=cfg["first"]
            for field in ("training","states"):
                cut=lambda s:[(v["step"],v["sha256"]) for v in s[field] if v["step"]<=last]
                assert cut(shared)==cut(record)
            assert cfg["schedule"]==shared["config"]["schedule"]
        costs.append(dict(arm=name,seconds=record["elapsed_seconds"],**record.get("cost",dict(
            own_updates=terminal,borrowed_updates=0,forward_training_calls=terminal,backward_calls=terminal,
            supervised_windows=terminal*8))))
    keys=sorted({k for row in rows for k in row})
    table(out/"training.csv",[{k:r.get(k) for k in keys} for r in rows])
    table(out/"training_cost.csv",costs)
    return saved


def interaction_table(out, rows):
    output=[]
    for (split,policy,arm),items in groups(rows,("split","policy","arm")).items():
        for scope,filtered in (("all",items),("eligible",[r for r in items if r["eligible"]])):
            if not filtered:
                continue
            names=("correct_correct","correct_wrong","wrong_correct","wrong_wrong")
            tracks=groups(filtered,("trajectory",))
            cells=np.array([[mean(r[n] for r in track) for n in names] for track in tracks.values()])
            a,b,c,d=cells.T
            values=(c-a)-(d-b)
            ix=np.random.default_rng(42).integers(len(cells),size=(10000,len(cells)))
            low,high=np.percentile(values[ix].mean(1),[2.5,97.5])
            output.append(dict(split=split,policy=policy,arm=arm,scope=scope,tracks=len(tracks),windows=len(filtered),
                **dict(zip(names,cells.mean(0))),interaction=float(values.mean()),lower=float(low),upper=float(high)))
    table(out/"history_pairing_interactions.csv",output)


def fixed_fields(out,assessor):
    view,predictions=assessor.example
    case=assessor.plan["case"]
    i,=[i for i,c in enumerate(view.data.cases) if (c["file"],c["start"])==(case["file"],case["start"])]
    anchor=assessor.frozen["selection"]["anchor"]
    q=predictions[anchor]-view.current
    examples={**fields(view),"E1_current":view.target-view.current,"q":q,"final_error":view.target-predictions[anchor]}
    lead=case["lead"]-1
    table(out/"fixed_fields.csv",[dict(field=field,channel=channel,y=y,x=x,value=value)
          for field,z in examples.items() for channel,plane in zip(("u","v"),z[i,:,lead].tolist())
          for y,row in enumerate(plane) for x,value in enumerate(row)])


def explicit_baselines(out):
    axes={"scores":(),"leads":("lead",),"trajectories":("trajectory",),"regimes":("re",),"channels":("channel",)}
    for name,extra in axes.items():
        path=out/f"{name}.csv"
        rows=read_rows(path)
        dims=("split","policy",*extra)
        def identity(row):
            return tuple(row[k] for k in dims)
        scores={(identity(r),r["arm"]):float(r["mse"]) for r in rows}
        for r in rows:
            aligned=identity(r)
            now=float(r["mse"])
            baseline_b=scores[(aligned,"B")]
            assert abs(float(r["s3_mse"])-baseline_b)<1e-15
            r.update(B_mse=baseline_b,C_B=r["C_delta"],U_B=r["U_delta"],G_B=r["G_delta"],
                     cosine_B=r["global_delta_cosine"])
            assert abs(baseline_b-now-float(r["G_B"]))<1e-15
            loss=r["arm"].split("__")[0].rsplit("_",1)[-1]
            for column,control in (("B_pct","B"),("A0_pct",f"A0_{loss}"),("old_ID_pct","ID_TM2")):
                baseline=scores.get((aligned,control))
                r[column]=100*(1-now/baseline) if baseline else None
        table(path,rows)
    path=out/"history_gain_decomposition.csv"
    rows=read_rows(path)
    for r in rows:
        denominator=sqrt(float(r["U_H"])*float(r["mse_missing"]))
        r["cosine_H"]=float(r["C_H"])/denominator if denominator else None
    table(path,rows)


def replay_previous(out):
    path=PRIOR/"scores.csv"
    proof=read_json(PRIOR/"artifact_audit.json")
    assert proof["passed"] and sha(path)==proof["files"]["scores.csv"]
    previous={(r["split"],r["arm"]):float(r["mse"]) for r in read_rows(path) if r["policy"]=="final"}
    compared=[]
    for row in read_rows(out/"scores.csv"):
        arm=row["arm"]
        if arm not in ("Native","S3","IB_MSE","IB_EN","ID_MSE","ID_EN","ID_TM2","I0_TM1_old"):
            continue
        reference=previous[row["split"],"I0_TM1" if arm=="I0_TM1_old" else arm]
        now=float(row["mse"])
        error=abs(now-reference)
        assert error<2e-10,(row["split"],arm,reference,now)
        compared.append(dict(split=row["split"],policy=row["policy"],arm=arm,
                             archived_mse=reference,replayed_mse=now,absolute_error=error))
    assert len(compared)>=90
    table(out/"historical_reproduction.csv",compared)
    return dict(cells=len(compared),max_absolute_error=max(row["absolute_error"] for row in compared))


def finish(assessor, outputs, independent, figures):
    out=assessor.study.out
    frozen=assessor.frozen
    assert outputs["identity_max_error"]<1e-15 and outputs["delta_identity_max_error"]<1e-15
    assert max(r["absolute_error"] for r in outputs["independent_recomputation"])<1e-15
    lineage=audit_lineage(out,frozen)
    donors=audit_donors(out,frozen,lineage)
    checkpoints=ledger(out,frozen,lineage)
    table(out/"gradient_diagnostics.csv",frozen["gradients"]+[
        row for group in frozen["scopes"].values() for row in group["gradients"]])
    interaction_table(out,assessor.eligible)
    explicit_baselines(out)
    legacy=replay_previous(out)
    fixed_fields(out,assessor)
    paths=audit_publication(assessor)
    lookup={(r["split"],r["policy"],r["arm"]):float(r["mse"]) for r in read_rows(out/"scores.csv")}
    for key,rows in groups(read_rows(out/"leads.csv"),("split","policy","arm")).items():
        assert sorted(int(row["lead"]) for row in rows)==list(range(1,21))
        assert abs(mean(float(row["mse"]) for row in rows)-lookup[key])<1e-15
    validation=sha(out/"FROZEN.json")
    atomic_json(out/"verification.json",dict(outputs,freeze_sha256=validation,reference_exclusion=True,
        donors=donors,independent=independent,legacy_replay=legacy,checkpoint_evidence=assessor.checkpoints,publication=paths,
        release_identities=assessor.release_identities,budget=frozen["training_cost"]))
    from .report import report
    report(out,figures,frozen,assessor.plan)
    images={}
    for fig in sorted(figures.glob("*.png")):
        with Image.open(fig) as image:
            assert min(image.size)>300
            image.verify()
        images[fig.name]=sha(fig)
    assert len(images)==11
    code=sorted(Path(__file__).parent.glob("*.py"))+[ROOT/"research/corrector_incremental_structure"/name
                                                    for name in ("fit.py","model.py")]
    data={str(path.relative_to(out)):sha(path) for path in out.rglob("*") if path.is_file() and
          path.name!="artifact_audit.json" and path.suffix in (".json",".md",".csv",".gz",".pt")}
    atomic_json(out/"artifact_audit.json",dict(passed=True,freeze_sha256=validation,files=data,figures=images,
        source_files={str(path.relative_to(ROOT)):sha(path) for path in code},checkpoints=checkpoints,
        training=frozen["training_cost"]))
    print("AUDIT COMPLETE",frozen["training_cost"],flush=True)
