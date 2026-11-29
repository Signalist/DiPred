"""Independently certify identities, checkpoint states and the complete delivery."""

from collections import Counter, defaultdict
from math import isfinite
from statistics import mean

import torch
from PIL import Image

from research.corrector.run import sha
from research.corrector_residual_feedback.data import guard
from research.corrector_residual_feedback.fit import state_digest
from research.corrector_spacetime_optimization.fit import config_hash
from research.corrector_spacetime_validation.fit import atomic_json
from research.corrector_window_study.data import read_json

from .loss import weights_for
from .math_verification import verify_math
from .matrix import BRANCHES, CHECKPOINTS, PRESSURE, grid, mse_arm, pressure_grid
from .protocol import FIGURES, OUT, ROOT
from .report import draw_figures, read, write_report

REQUIRED = ("PROTOCOL.md", "hypotheses.json", "experiment_plan.json", "model_contract.json", "loss_contract.json",
            "data_roles.json", "reference_lineage.json", "reuse_audit.json", "boundary_statistics.csv",
            "boundary_loss_verification.json", "factorial_scores.csv", "factorial_effects.csv", "loss_ablation.csv",
            "boundary_ablation.csv", "input_boundary_interactions.csv", "gradient_diagnostics.csv", "training.csv", "training_cost.csv",
            "scores.csv", "leads.csv", "trajectories.csv", "regimes.csv", "channels.csv", "contrasts.csv",
            "boundary_matching.csv", "holdout_results.csv", "inference_cost.csv", "exploration_log.md",
            "selections.json", "FROZEN.json", "verification.json", "DECISION_REPORT.md")


def verify_fits(frozen):
    common = read_json(OUT / "common_weights.json")["weights"]
    verified = Counter()
    for scope in ("main", *PRESSURE):
        plans = grid() if scope == "main" else pressure_grid()
        models = read_json(OUT / f"fits_{scope}.json")["models"]
        assert set(plans) == set(models)
        for arm, record in models.items():
            spec = plans[arm]
            config = record.get("config", record.get("origin_config"))
            expected = weights_for(spec, common)
            assert record["specification"] == spec and config["weights"] == expected
            assert config["updates"] == 6000 and config["seed"] == 42
            rows = record["training"]
            assert [r["step"] for r in rows] == list(CHECKPOINTS)
            verified["reused" if record["reused"] else "new"] += 1
            if record["reused"]:
                continue
            assert config_hash(config) == record["config_hash"]
            assert config["terminal"] == 6000 and config["width"] == 32 and config["clip"] == 1.
            assert config["layout"] == "NCDHW" and config["batch"] == 8 and config["history"]
            assert all(isfinite(r["gradient_norm"]) and isfinite(r["mse"]) for r in rows if r["step"] > config["first"])
            parent = models[mse_arm(spec["branch"])]
            if config["first"]:
                assert config["first"] == 1000
                assert config["shared"]["training"] == parent["training"][:7] == rows[:7]
                assert sha(ROOT / config["shared"]["path"]) == config["shared"]["sha256"]
            else:
                zero = torch.load(ROOT / rows[0]["path"], map_location="cpu", weights_only=True)
                assert not torch.count_nonzero(zero["4.weight"]) and not torch.count_nonzero(zero["4.bias"])
            archived = record["states"]
            assert [s["step"] for s in archived] == [r["step"] for r in rows if not config["first"] or r["step"] > 1000]
            for state in archived:
                step = state["step"]
                content = torch.load(ROOT / state["path"], map_location="cpu", weights_only=False)
                optimizer = content["optimizer"]
                assert content["config_hash"] == record["config_hash"] and content["schedule_sha256"] == config["schedule"]
                assert step == content["step"] == content["scheduler"]["last_epoch"]
                assert {int(v["step"]) for v in optimizer["state"].values()} == ({step} if step else set())
                assert set(content["rng"]) == {"python", "numpy", "torch", "cuda"}
                assert all(torch.isfinite(v[k]).all() for v in optimizer["state"].values() for k in ("exp_avg", "exp_avg_sq"))
                row = next(r for r in rows if r["step"] == step)
                saved = torch.load(ROOT / row["path"], map_location="cpu", weights_only=True)
                assert state_digest(content["model"]) == state_digest(saved)
                verified["states"] += 1
    count = frozen["training_count"]
    assert verified["reused"] == count["reused_main"] + count["reused_pressure"]
    assert verified["new"] == count["new_main"] + count["new_pressure"]
    assert count["technical_recovery"] <= 3 and count["optional"] <= 8
    return dict(verified)


def verify_metrics(proof, frozen):
    scopes = dict(development=24, development_extended=492, historical_test=24, period=96, period_new=48,
                  period_extended=168, historical_unique=264, holdout_upper=72, holdout_lower=90)
    score = {(r["split"], r["policy"], r["arm"]): r for r in read("scores")}
    assert len(score) == proof["score_cells"]
    leads = defaultdict(dict)
    for r in read("leads"):
        key = r["split"], r["policy"], r["arm"]
        i = int(r["lead"])
        assert i not in leads[key]
        assert abs(float(r["G"])-(2*float(r["C"])-float(r["U"]))) < 1e-15
        leads[key][i] = float(r["mse"])
    assert set(leads) == set(score)
    assert sum(len(v) for v in leads.values()) == proof["lead_cells"] == 20*len(score)
    for key, by_lead in leads.items():
        item = score[key]
        assert set(by_lead) == set(range(1,21))
        assert abs(mean(by_lead.values())-float(item["mse"])) < 1e-15
        assert abs(float(item["native_mse"])-float(item["mse"])-float(item["G"])) < 1e-15
    for scope, windows in scopes.items():
        expected = pressure_grid() if scope.startswith("holdout_") else grid()
        assert all((scope, "fixed", name) in score for name in expected)
        assert all(int(score[scope, "fixed", name]["windows"]) == windows for name in expected)
        if not scope.startswith("holdout_"):
            selected = frozen["selections"]["model_checkpoint"]
            assert all(int(score[scope, "selected", name]["step"]) == selected[name] for name in expected)
    for block in ("early", "middle", "late"):
        assert all(("development_"+block, policy, name) in score
                   for policy in ("fixed", "selected") for name in grid())
    boundary = defaultdict(set)
    for row in read("boundary_matching"):
        if row["cohort"] != "all" or row["channel"] != "all":
            continue
        key = row["split"], row["policy"], row["arm"]
        structure = row["structure"]
        assert structure not in boundary[key]
        boundary[key].add(structure)
        if structure in ("boundary_first", "boundary_second_1", "flow_boundary"):
            assert abs(float(row["matching_mse"])-leads[key][1]) < 1e-15
    assert set(boundary) == set(score)
    assert all(len(structures) == 6 for structures in boundary.values())
    audited = set()
    for r in proof["independent_scores"]:
        key = r["scope"], r["policy"], r["arm"]
        result = score[key]
        assert key not in audited
        audited.add(key)
        assert r["future_blind"] and r["absolute_error"] < 1e-15
        assert int(result["step"]) == r["step"]
        assert abs(float(result["mse"])-r["independent_numpy_mse"]) < 1e-15
    choices = frozen["selections"]
    for policy, selection in (("fixed", "extended"), ("selected", "early_checkpoint")):
        choice = choices[selection]
        expected = {(scope, state, arm) for scope, state, arm in score
                    if not scope.startswith("holdout_") and (state, arm) == (policy, choice["arm"])}
        assert expected and expected <= audited
        assert all(r["checkpoint"] == choice["checkpoint_sha256"] for r in proof["independent_scores"]
                   if (r["scope"], r["policy"], r["arm"]) in expected)
    assert all(r["labels"] == [99,66,33,0]*(2 if r["mode"] == "recompute" else 1) for r in proof["runtime"]["traces"])
    from .interventions import ARMS, POLICIES, donor_pairs
    from .protocol import window_plan

    cohorts = window_plan()
    for scope in ("train", "development_extended", "period_extended"):
        matched = list(donor_pairs(cohorts[scope], cohorts["train"]))
        intervention = read(f"history_interventions_{scope}")
        expected = set(POLICIES) | ({"donor"} if matched else set())
        assert len(intervention) == len(ARMS)*len(expected)*20
        assert {r["policy"] for r in intervention} == expected
        assert all(int(r["paired_windows"]) == (len(matched) if r["policy"] == "donor" else len(cohorts[scope]))
                   for r in intervention)
        assert scope != "train" or matched
        donors = read(f"history_donors_{scope}")
        if matched:
            def keys(row):
                return row["file"], row["start"]
            expected_pairs = {(keys(cohorts[scope][i]), keys(cohorts["train"][j])) for i,j in matched}
            actual_pairs = {((r["target_file"], int(r["target_start"])), (r["donor_file"], int(r["donor_start"])))
                            for r in donors}
            assert actual_pairs == expected_pairs and len(donors) == len(matched)
        else:
            assert len(donors) == 1 and donors[0]["status"] == "no_exact_re_donor"
    assert sum(r["policy"] == "fixed" and r["split"] == "period_extended" for r in read("factorial_scores")) == 32
    assert sum(r["policy"] == "fixed" and r["split"] == "period_extended" for r in read("factorial_effects")) == 30
    return dict(cells=len(score), lead_cells=proof["lead_cells"], numpy_cells=len(proof["independent_scores"]))


@torch.inference_mode(False)
def deliver(frozen):
    assert guard(OUT) == frozen
    proof = read_json(OUT / "verification.json")
    assert proof["freeze_sha256"] == sha(OUT / "FROZEN.json")
    assert proof["counts"] == frozen["training_count"]
    recovery = proof["direct_recovery"]
    assert recovery["zero_is_native"] and recovery["oracle_max_error"] < 1e-15
    assert read_json(OUT / "boundary_loss_verification.json") == verify_math()
    assert all(sha(ROOT / p) == digest for directory in ("checkpoints", "source") for p, digest in frozen[directory].items())
    fits = verify_fits(frozen)
    metrics = verify_metrics(proof, frozen)
    write_report(frozen)
    figures = draw_figures(frozen)
    assert len(figures) >= 16
    for file in figures:
        with Image.open(file) as image:
            assert min(image.size) >= 400
            image.verify()
    report = (OUT / "DECISION_REPORT.md").read_text(encoding="utf-8")
    assert len([r for r in report.splitlines() if r.startswith("## ") and r[3:4].isdigit()]) == 18
    assert all((OUT / name).is_file() for name in REQUIRED)
    files = {str(p.relative_to(OUT)): sha(p) for p in OUT.rglob("*")
             if p.is_file() and p.suffix in (".json", ".csv", ".md") and p.name != "artifact_audit.json"}
    result = dict(passed=True, freeze_sha256=proof["freeze_sha256"], counts=proof["counts"],
                  checks=fits, scores=metrics, files=files, source_files=frozen["source"],
                  checkpoints=frozen["checkpoints"], figures={p.name: sha(p) for p in figures})
    atomic_json(OUT / "artifact_audit.json", result)
    print("AUDIT COMPLETE", sha(OUT / "artifact_audit.json"), fits, metrics, flush=True)
