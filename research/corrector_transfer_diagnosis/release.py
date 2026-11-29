"""Audit new states and sign exactly the transfer diagnosis deliverables."""
from math import isfinite
from pathlib import Path

import torch
from PIL import Image

from research.corrector.run import sha
from research.corrector_incremental_structure.audit import verify_state
from research.corrector_residual_feedback.data import guard
from research.corrector_spacetime_optimization.fit import config_hash
from research.corrector_spacetime_validation.fit import atomic_json
from research.corrector_window_study.data import ROOT, read_json

from .development import keyed_table
from .protocol import FIGURES, OUT, STEPS


def checkpoint_ledger(frozen):
    checkpoints,table,costs={},[],[]
    new=frozen["new_models"]
    records={spec["config"]["name"]:spec for item in new.values() for spec in (item["prefix"],item["head"])}
    records.update({key:frozen["models"][key]["spec"] for key in frozen["optional"]})
    assert len(records)==sum(frozen["training_cost"].values())<=16
    assert frozen["training_cost"]["reference_training"]==0
    for name,record in records.items():
        cfg=record["config"]
        assert config_hash(cfg)==record["config_hash"]
        assert (cfg["seed"],cfg["layout"],cfg["batch"],cfg["updates"])==(42,"NCDHW",8,6000)
        assert (cfg["lr"],cfg["lr_end"],cfg["clip"],cfg["weight_decay"])==(.001,1e-6,1.,1e-5)
        terminal=record["final"]["step"]
        assert [r["step"] for r in record["training"]]==[s for s in STEPS if s<=terminal]
        assert len(record["states"])==len(record["training"])
        for row,state in zip(record["training"],record["states"]):
            cp=OUT/row["checkpoint"]
            saved=OUT/state["path"]
            for path,digest in ((cp,row["sha256"]),(saved,state["sha256"])):
                assert sha(path)==digest,path
                checkpoints[str(path.relative_to(ROOT))]=digest
            assert isfinite(row["train_mse"]) and row["step"]==state["step"]
            if row["loss"] is not None:
                assert all(isfinite(row[k]) for k in ("loss","grad","postclip","clip_frequency"))
            if state["borrowed"]:
                assert row["step"]<=cfg["first"]==1000
            else:
                verify_state(OUT,cfg,state,cp)
            if row["step"]==0:
                assert row["train_C_delta"]==row["train_U_delta"]==row["train_G_delta"]==0
            table.append(dict(row,arm=name,config_hash=record["config_hash"]))
        costs.append(dict(arm=name,seconds=record["elapsed_seconds"],**record["cost"]))
    for arm,item in new.items():
        first,head=item["prefix"],item["head"]
        assert head["config"]["shared"]==first["states"][-1]["sha256"]
        assert head["config"]["model"]["weights"]=={"energy":frozen["beta"]}
        assert head["config"]["inputs"]==first["config"]["inputs"]
        assert head["config"]["schedule"]==first["config"]["schedule"]
        assert [s["sha256"] for s in first["states"]]==[s["sha256"] for s in head["states"][:7]]
    for fold in range(2):
        a,b=(new[f"{arm}_EN_ref{fold}"]["head"]["config"] for arm in ("A0","AE0"))
        assert all(a[k]==b[k] for k in ("inputs","scale","schedule","basis"))
    keyed_table(OUT/"training.csv",table)
    keyed_table(OUT/"training_cost.csv",costs)
    return checkpoints


def deliver(frozen):
    assert guard(OUT)==frozen
    proof=read_json(OUT/"verification.json")
    assert proof["freeze_sha256"]==sha(OUT/"FROZEN.json")
    assert proof["training_cost"]==frozen["training_cost"]
    assert proof["lead_scores"]==20*proof["scores"]
    assert all(r["absolute_error"]<1e-15 for r in proof["numpy_recomputed"])
    assert proof["replay"]["max_error"]<2e-10
    assert all(r["labels"]==[99,66,33,0]*(2 if r["mode"]=="recompute" else 1) for r in proof["runtime"]["traces"])
    checkpoints=checkpoint_ledger(frozen)
    from .report import generate
    generate(frozen)
    signed={}
    for pic in sorted(FIGURES.glob("*.png")):
        with Image.open(pic) as image:
            assert min(image.size)>280
            image.verify()
        signed[pic.name]=sha(pic)
    assert len(signed)==16
    sources={str(p.relative_to(ROOT)):sha(p) for p in Path(__file__).parent.glob("*.py")}
    data={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob("*") if p.is_file() and
          p.name!="artifact_audit.json" and p.suffix in (".json",".md",".csv",".gz",".pt")}
    files=("PROTOCOL.md","hypotheses.json","experiment_plan.json","data_roles.json","reference_reuse_audit.json",
           "reference_switch_matrix.csv","reference_distribution.csv","temporal_transfer.csv","trajectory_concentration.csv",
           "lead_gain_decomposition.csv","observable_strata.csv","development_expansion.json","development_selection_comparison.csv",
           "training.csv","scores.csv","leads.csv","trajectories.csv","regimes.csv","channels.csv","contrasts.csv","holdout_results.csv",
           "inference_cost.csv","exploration_log.md","selections.json","FROZEN.json","verification.json","DECISION_REPORT.md")
    assert set(files)<=set(data)
    atomic_json(OUT/"artifact_audit.json",dict(passed=True,freeze_sha256=proof["freeze_sha256"],files=data,figures=signed,
                source_files=sources,checkpoints=checkpoints,training=frozen["training_cost"]))
    print("AUDIT COMPLETE",proof["scores"],proof["lead_scores"],frozen["training_cost"],flush=True)
