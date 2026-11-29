"""Fit all registered cells under a single shared prefix per branch and cohort."""

from research.corrector_incremental_structure.teachers import outer_bundles
from research.corrector_spacetime_validation.fit import atomic_json
from research.corrector_window_study.data import read_json

from .archive import pressure_library
from .fit import Trainer, signed_prefix
from .loss import weights_for
from .matrix import BRANCHES, PREFIX, PRESSURE, grid, mse_arm, pressure_grid
from .preparation import inputs, prepare
from .protocol import OUT


def fit_group(scope, cases, features, history, scale, schedule, initial, specs, common, archives, prefixes):
    records, prefix_projects = {}, {}
    for branch in BRANCHES:
        trainer = Trainer(scope, cases, features[branch], history, scale, schedule, initial)
        mse = mse_arm(branch)
        matching = archives.get(branch, {})
        if () in matching:
            plain = matching[()]
            records[mse] = dict(plain, specification=specs[mse])
            if branch in prefixes:
                prefix = dict(prefixes[branch], training=plain["training"][:7])
            else:
                recovery = trainer.fit(mse+"-prefix", specs[mse], {}, terminal=PREFIX, replay=plain)
                prefix_projects[branch] = recovery
                prefix = signed_prefix(recovery, rows=plain["training"])
        else:
            plain = trainer.fit(mse, specs[mse], {})
            records[mse] = dict(plain, specification=specs[mse])
            prefix = signed_prefix(plain)
        for name, spec in specs.items():
            if spec["branch"] != branch or name == mse:
                continue
            weights = weights_for(spec, common)
            key = tuple(sorted(weights.items()))
            record = matching[key] if key in matching else trainer.fit(name, spec, weights, prefix)
            records[name] = dict(record, specification=spec)
    assert set(records) == set(specs)
    atomic_json(OUT / f"fits_{scope}.json", dict(models=records, prefix_projects=prefix_projects))
    return records, prefix_projects


def train_all(study):
    train, features, history, original, original_input, expanded, expanded_input, archive, prefixes, common, initial = prepare(study)
    # The first archive recovery diverged at step 500. Use one exact new CR0 chain.
    main_archive = {**archive, "CR0": {}}
    main = fit_group("main", train, features, history, study.scale, study.schedule, initial,
                     grid(), common, main_archive, prefixes)
    outer = {}
    lineage = read_json(OUT / "reference_lineage.json")
    for scope in PRESSURE:
        active, held, schedule = outer_bundles(study, train, scope)
        history, features = inputs(active.data, study, active.scale, active.historical, BRANCHES)
        archive_outer, outer_prefixes = pressure_library(scope, active, features, schedule)
        outer[scope] = fit_group(scope, active.data, features, history, active.scale, schedule, initial,
                                 pressure_grid(), common, archive_outer, outer_prefixes)
        lineage[scope] = active.identity
    atomic_json(OUT / "reference_lineage.json", lineage)
    return main, outer, (original, original_input, expanded, expanded_input), archive
