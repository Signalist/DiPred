"""Build an exact no-observed-error comparison for the three trained time experts."""

from pathlib import Path

import pandas as pd
import torch

from acquire_poitiers import sha_file, write
import extend_mixed_budget as budget
from fit_crossfit_experts import OUT as CROSSFIT, NAMES, pools, SEEDS
from fit_larger_sources import OUT as LARGE
from fit_mixed_native import KEYS, packed
from fit_operator import predict, restore
from fit_signed_state import inputs, readouts
from fit_support_budget import INTERVENTIONS, replace_errors
from fit_temporal_coverage import OUT as TIMES, old_bundles
from match_ensemble_variance import OUT as COMBINED
from probe_repeatability import PANEL_NAMES, load_panels
from ridge_data import FOLDS, fold_arrays
from run_innovations import read_json
from score_components import checked
from score_external import GZIP

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "ensemble_support"


def model_pair(seed, fold, short, stamp):
    short_base = TIMES / str(seed)
    source = budget.ROOT / f"budget_seed{seed}"
    long_models = read_json(source / "receipt.json")["fits"]
    main = read_json(COMBINED / "receipt.json")
    blank_checkpoints, signed_checkpoints = {}, {}
    outer = str(fold)
    for name in NAMES:
        part = name.replace("_signed", "_blank")
        key = f"{outer}/{part}"
        if part == "middle_blank":
            base = short_base / key
            assert sha_file(base / "receipt.json") == read_json(short_base / "receipt.json")["fits"][key]
            draws = budget.ordered_draws(short["rows"], seed + fold)
            assert draws[:480] == read_json(base / "order.json")
            candidate = OUT / "middle" / str(seed) / key
            budget.fit(short, draws, base, part, candidate, stamp)
        else:
            candidate = source / key
            assert sha_file(candidate / "receipt.json") == long_models[key]
        blank_checkpoints[name] = candidate

        if name == "middle_signed":
            d = CROSSFIT / "42" / "outer" if seed == 42 else COMBINED / "additional" / str(seed)
        else:
            d = source
        signature = f"{seed}/{outer}/{name}"
        candidate = d / outer / name
        assert sha_file(candidate / "receipt.json") == main["updated_models"].get(signature, main["reused_models"].get(signature))
        signed_checkpoints[name] = candidate
    return blank_checkpoints, signed_checkpoints


def run():
    panels, encoded, data = load_panels()
    previous, cache = old_bundles()
    full = packed((*encoded, previous))
    OUT.mkdir(parents=True, exist_ok=True)
    definition = OUT / "definition.json"
    settings = dict(code=sha_file(__file__), protocol=sha_file(ROOT/"ENSEMBLE_SUPPORT_PROTOCOL.md"), data=data,
                    extra=cache, signed_ensembles=sha_file(COMBINED/"receipt.json"),
                    temporal={str(seed): sha_file(TIMES/str(seed)/"receipt.json") for seed in SEEDS},
                    trained_budget={str(seed): sha_file(budget.ROOT/f"budget_seed{seed}"/"receipt.json") for seed in SEEDS},
                    updates=960, seeds=list(SEEDS))
    if definition.exists():
        assert read_json(definition) == settings
    else:
        write(definition, settings)

    rows, seeds_only, fits = [], {}, {}
    for seed in SEEDS:
        budget.SEED = seed
        end = checked(LARGE/str(seed), "source_counts.csv")
        all_times = checked(TIMES/str(seed), "temporal_source.csv")
        for fold, held in enumerate(FOLDS):
            _, short, _ = pools(full, end, all_times, fold)
            assert set(short["rows"].group).isdisjoint(held)
            blank, signed = model_pair(seed, fold, short, sha_file(definition))
            fits[f"{seed}/{fold}/middle_blank"] = sha_file(blank["middle_signed"]/"receipt.json")
            models = [restore(p, 960) for p in blank.values()]
            interventions = [restore(p, 960) for p in signed.values()]
            for scope, panel, q in zip(PANEL_NAMES, panels, encoded):
                _, j = fold_arrays(panel["rows"].to_dict("records"), held)
                assert set(short["rows"].file).isdisjoint(panel["rows"].iloc[j].file)
                meta = inputs(panel, j)
                members = [predict(model, q, j, "solve_blank") for model in models]
                a = torch.stack(members).mean(dim=0)
                altered = replace_errors(q, INTERVENTIONS["mixed_mispaired"])
                b = torch.stack([predict(net, altered, j, "solve_aligned") for net in interventions]).mean(dim=0)
                for name, value in (("diverse_times_blank", a), ("time_ensemble_same_weight_mispaired", b)):
                    rows.extend(dict(r, scope=scope) for r in readouts(meta, value, name, 0, seed, "numerical", fold))
                stack = seeds_only.setdefault((scope, fold), (meta, []))[1]
                stack.append(members[-1])
            print(seed, fold, "blank ensemble matched", flush=True)
    for (scope, fold), (meta, stack) in seeds_only.items():
        assert len(stack) == 3
        mean = torch.stack(stack).mean(dim=0)
        rows.extend(dict(r, scope=scope) for r in readouts(meta, mean, "diverse_seeds_blank", 0, 42, "numerical", fold))
    raw = pd.DataFrame(rows)
    raw = raw.assign(first=raw.mse.where(raw.lead.eq(1)), early5=raw.mse.where(raw.lead.le(5)),
                     late5=raw.mse.where(raw.lead.ge(16)))
    key = ["scope", *KEYS, "seed", "arm"]
    assert not raw.duplicated(key + ["lead"]).any() and raw.groupby(key).lead.nunique().eq(20).all()
    result = OUT / "physical_leads.csv.gz"
    raw.to_csv(result, index=False, compression=GZIP)
    write(OUT / "receipt.json", dict(definition=sha_file(definition), fits=fits, updates=len(fits)*960,
          training_prefix_replay_updates=len(fits)*480, new_native_denoises=0, new_confirmation_opened=0,
          products={result.name: sha_file(result)}))


if __name__ == "__main__":
    run()
