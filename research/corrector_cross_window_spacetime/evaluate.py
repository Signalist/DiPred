"""Gate historical observations, replay frozen references and score new heads."""

from types import SimpleNamespace

import torch

from research.corrector.run import sha
from research.corrector_anchored_history.references import materialize_norm
from research.corrector_anchored_history.stack import full_main
from research.corrector_incremental_structure.validation import reuse_period_cache
from research.corrector_residual_feedback.data import guard
from research.corrector_spacetime_validation.expansion import period_data
from research.corrector_spacetime_validation.fit import atomic_json
from research.corrector_spacetime_validation.outer import subset
from research.corrector_transfer_diagnosis.candidates import baseline_outputs, candidate_output
from research.corrector_transfer_diagnosis.evaluate import independent_score
from research.corrector_transfer_diagnosis.historical import pressure_views
from research.corrector_transfer_diagnosis.references import basis_from
from research.corrector_window_study.data import read_json, tensor_sha

from .analysis import contrast_rows
from .data import assemble
from .matrix import BRANCHES, PRESSURE
from .model import correction, design
from .preparation import inputs
from .protocol import ANCHORED, OUT, ROOT, window_plan
from .scoring import Scorebook
from .weights import load_archived

REFERENCES = ("I0_MSE_500", "I0_EN", "IB_MSE", "IB_EN", "ID_MSE", "ID_EN", "ID_TM2", "AE0_MSE", "AE0_EN", "AE1_EN")


def records(scope):
    return read_json(OUT / f"fits_{scope}.json")["models"]


def checkpoint(model, step):
    return next(r for r in model["training"] if r["step"] == step)


def forecast(row, features, scale):
    assert sha(ROOT / row["path"]) == row["sha256"]
    model = load_archived(row, features.device)
    return torch.cat([correction(model, part, scale) for part in features.split(8)])


@torch.inference_mode()
def scoring(study, view, scope, methods, recipes, basis, choices, book, verification, extra=None):
    data = view.data
    scale = view.scale
    comparators = extra or {}
    branches = (*BRANCHES, *(x for x in comparators))
    history, feature = inputs(data, study, scale, view.historical, branches)
    baselines = dict(baseline_outputs(view))
    baseline_steps = {"Native": 0, "S3": 6000, "B": 6000}
    for name in REFERENCES:
        if name in recipes:
            ref = recipes[name]
            baselines[name] = candidate_output(study, view, ref, ref["fixed"], basis)
            baseline_steps[name] = ref["fixed"]
    for name, spec in comparators.items():
        baselines[name] = forecast(checkpoint(spec, 6000), feature[name], scale)
        baseline_steps[name] = 6000
    policies = ["fixed"]
    if not scope.startswith("holdout_"):
        policies.append("selected")
    for policy in policies:
        for arm, output in baselines.items():
            book.add(scope, policy, arm, data, output, scale, baseline_steps[arm])
    primary = choices["extended"]["arm"]
    early = choices["early_checkpoint"]["arm"]
    for name, method in methods.items():
        branch = method["specification"]["branch"]
        checks = {
            "fixed": name == primary or name.endswith(("J4-cross-add", "F1111")),
            "selected": name == early,
        }
        estimates = {}
        for policy in policies:
            step = 6000 if policy == "fixed" else choices["model_checkpoint"][name]
            row = checkpoint(method, step)
            if step not in estimates:
                estimates[step] = forecast(row, feature[branch], scale)
            actual = estimates[step]
            book.add(scope, policy, name, data, actual, scale, step)
            if checks[policy]:
                num = independent_score(data, actual)
                error = abs(book.scores[-1]["mse"]-num)
                altered = SimpleNamespace(**vars(data))
                altered.y = altered.y.roll(1, 0) + .03125
                repeat = design(altered.x, altered.p, study.norm, scale, branch, history, view.historical)
                assert torch.equal(repeat, feature[branch])
                assert torch.equal(actual[:8], forecast(row, repeat[:8], scale))
                assert error < 1e-15
                verification.append(dict(scope=scope, arm=name, policy=policy, step=step, checkpoint=row["sha256"],
                                         independent_numpy_mse=num, absolute_error=error, future_blind=True))
    print("SCORED", scope, len(data.cases), len(methods), flush=True)


@torch.inference_mode()
def evaluate(study, frozen):
    assert guard(OUT) == frozen
    assert all(sha(ROOT / path) == digest for path, digest in frozen["source"].items())
    assert all(sha(ROOT / path) == digest for path, digest in frozen["checkpoints"].items())
    from .interventions import interventions
    from .publication import benchmark, fixed_fields
    from .release import deliver

    archive = read_json(ANCHORED / "FROZEN.json")
    reference = read_json(ANCHORED / "reference_plan.json")
    basis = basis_from(archive)
    scopes = window_plan()
    old = study.get("development")[0]
    expanded = assemble(study, scopes["development_extended"], old, "development_extended")
    norm = materialize_norm(archive["normalization"], old.p)
    main = records("main")
    native = old.p[:1].double()
    truth = old.y[:1].double()
    oracle = truth-native
    zero_recovery = torch.equal(native+torch.zeros_like(native), native)
    oracle_recovery = float((native+oracle-truth).abs().max())
    assert zero_recovery and oracle_recovery < 1e-15
    table = Scorebook()
    proof, identities = [], {}
    extra = read_json(OUT / "reuse_audit.json")["comparator_sources"]
    train = study.get("train")[0]
    train_view = SimpleNamespace(data=train, historical=train.historical_prediction, scale=study.scale)
    interventions(study, train_view, train, main, "train")
    del train_view

    def collect(name, value):
        identities[name] = value.identity
        scoring(study, value, name, main, frozen["references"], basis, frozen["selections"], table, proof, extra)

    for label, data in (("development", old), ("development_extended", expanded)):
        view = full_main(study, data, reference, basis, norm, study.scale, label)
        collect(label, view)
        if label == "development":
            runtime = benchmark(study, view, main, frozen)
            fixed_fields(study, view, main, frozen)
        else:
            interventions(study, view, train, main, "development_extended")
            for block in ("early", "middle", "late"):
                local = subset(data, [i for i, r in enumerate(data.cases) if r["block"] == block])
                case = f"development_{block}"
                collect(case, full_main(study, local, reference, basis, norm, study.scale, case))
    del expanded, view
    old_test = study.historical()
    reuse_period_cache(study)
    continuous, trace = period_data(study, old_test)
    late = subset(continuous, [i for i, r in enumerate(continuous.cases) if r["beyond_prior_window"]])
    extended = assemble(study, scopes["period_extended"], continuous, "period_extended")
    fields = ("p", "x", "y", "previous_x", "previous_p")
    dedup = SimpleNamespace(cases=continuous.cases+extended.cases,
                            **{k: torch.cat((getattr(continuous, k), getattr(extended, k))) for k in fields})
    assert len({(r["file"], r["start"]) for r in dedup.cases}) == len(dedup.cases) == 264
    for label, data in (("historical_test", old_test), ("period", continuous), ("period_new", late),
                        ("period_extended", extended), ("historical_unique", dedup)):
        view = full_main(study, data, reference, basis, norm, study.scale, label)
        collect(label, view)
        if label == "period_extended":
            interventions(study, view, train, main, label)
    del view, train
    for label, view, old_methods in pressure_views(study, archive, basis):
        scope = label.rsplit("_", 1)[-1]
        assert scope in PRESSURE and {r["re"] for r in view.data.cases} == {PRESSURE[scope]}
        lineage = read_json(OUT / "reference_lineage.json")[scope]
        assert tensor_sha(view.historical.float()) == lineage["held_history"]
        assert tensor_sha(view.s3.float()) == lineage["held_current"]
        view.scale = lineage["scale"]
        identities[label] = view.identity
        scoring(study, view, label, records(scope), old_methods, basis, frozen["selections"], table, proof)
    table.write()
    contrast_rows(table, frozen)
    verification = dict(freeze_sha256=sha(OUT / "FROZEN.json"), independent_scores=proof, cohorts=identities,
                        runtime=runtime, period_provenance=trace, counts=frozen["training_count"],
                        score_cells=len(table.scores), lead_cells=len(table.leads),
                        direct_recovery=dict(zero_is_native=zero_recovery, oracle_max_error=oracle_recovery))
    atomic_json(OUT / "verification.json", verification)
    deliver(frozen)
