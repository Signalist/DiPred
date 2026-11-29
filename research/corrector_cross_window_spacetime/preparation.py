"""Prepare auditable train/development identities, archives and common coefficients."""

from research.corrector.run import sha
from research.corrector_residual_feedback.run import references, rms
from research.corrector_spacetime_validation.fit import atomic_json
from research.corrector_window_study.data import read_json, tensor_sha

from .archive import historical_library
from .data import assemble, deployed_history
from .diagnostics import boundary_diagnostics
from .model import BRANCHES, design, historical_residual
from .protocol import FEEDBACK, OUT, ROOT
from .weights import select


def inputs(data, study, scale, reference, branches=BRANCHES):
    history = historical_residual(data.x, data.previous_p)
    return history, {b: design(data.x, data.p, study.norm, scale, b, history, reference) for b in branches}


def prepare(study):
    train, _, _ = study.get("train")
    assert abs(rms(train) - study.scale) < 1e-14
    # Read only metadata and predictions from the declared training cohort.
    boundary = OUT / "boundary_statistics.csv"
    if not boundary.is_file():
        boundary_diagnostics(train)
    print("TRAIN BOUNDARY DIAGNOSTICS", sha(boundary), flush=True)
    original, _, _ = study.get("development")
    expanded = assemble(study, read_json(OUT / "development_expansion.json")["rows"],
                        original, "development_extended")
    past, complete = deployed_history(study, expanded)
    history, train_input = inputs(train, study, study.scale, train.historical_prediction)
    _, original_input = inputs(original, study, study.scale, original.historical_prediction)
    _, expanded_input = inputs(expanded, study, study.scale, past)
    library, prefixes = historical_library(study, train, original_input, train_input)
    for name, records in library.items():
        print("VERIFIED ARCHIVES", name, len(records), flush=True)
    weights = select(library, expanded, expanded_input, train, train_input, (history/study.scale).float(), study.scale)
    oof = [dict(fold=r["fold"], train_files=r["training_files"], held_files=r["holdout_files"], own_scale=r["rms"],
                path=str((FEEDBACK / r["reference"]["checkpoint"]).relative_to(ROOT)), sha256=r["reference"]["sha256"])
           for r in study.crossfit["folds"]]
    assert sorted(file for r in oof for file in r["held_files"]) == sorted({r["file"] for r in train.cases})
    assert all(not set(r["train_files"]) & set(r["held_files"]) and sha(ROOT / r["path"]) == r["sha256"] for r in oof)
    lineage = dict(backbone=study.triplets.source.identity, schedule=tensor_sha(study.schedule), scale=study.scale,
                   main=dict(oof=oof, complete=complete, train_past=tensor_sha(train.historical_prediction),
                             original_dev_past=tensor_sha(original.historical_prediction), expanded_dev_past=tensor_sha(past)),
                   design={role: {b: tensor_sha(z) for b, z in designs.items()}
                           for role, designs in (("train", train_input), ("development", original_input),
                                                 ("development_extended", expanded_input))})
    atomic_json(OUT / "reference_lineage.json", lineage)
    initial = references()[2]
    return train, train_input, history, original, original_input, expanded, expanded_input, library, prefixes, weights, initial
