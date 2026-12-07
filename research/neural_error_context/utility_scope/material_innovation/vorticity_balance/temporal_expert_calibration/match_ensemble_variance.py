"""Compare training-times diversity and same-origin seed averaging at equal readout count."""

from pathlib import Path

import pandas as pd
import torch

from acquire_poitiers import sha_file, write
import extend_mixed_budget as budget
from fit_crossfit_experts import NAMES, OUT as OOF, SEEDS, known_model, pools
from fit_larger_sources import OUT as LARGE
from fit_mixed_native import KEYS, packed
from fit_operator import predict
from fit_signed_state import inputs, readouts
from fit_temporal_coverage import OUT as TIMES, old_bundles
from probe_repeatability import PANEL_NAMES, load_panels
from ridge_data import FOLDS, fold_arrays
from run_innovations import read_json
from score_components import checked
from score_external import GZIP

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "ensemble_comparison"
CANDIDATES = ("diverse_times", "diverse_seeds", "diverse_times_seeds", "nine_readouts")


def emit(pred, meta, name, seed, scope, fold):
    return [dict(r, scope=scope) for r in readouts(meta, pred, name, 0, seed, "numerical", fold)]


def run():
    panels, encoded, identity = load_panels()
    extra, written = old_bundles()
    block = packed((*encoded, extra))
    OUT.mkdir(parents=True, exist_ok=True)
    definition = OUT / "definition.json"
    references = {str(s): dict(budget=sha_file(budget.ROOT / f"budget_seed{s}" / "receipt.json"),
                  times=sha_file(TIMES / str(s) / "receipt.json"), endpoints=sha_file(LARGE / str(s) / "receipt.json"))
                  for s in SEEDS}
    settings = dict(data=identity, old=written, code=sha_file(__file__), expert_code=sha_file(ROOT / "fit_crossfit_experts.py"),
                    protocol=sha_file(ROOT / "ENSEMBLE_CONTROL_PROTOCOL.md"), previous=references,
                    updates_per_model=960, seeds=list(SEEDS), members=list(NAMES), reused_seed42=sha_file(OOF/"42"/"receipt.json"))
    if definition.exists():
        assert read_json(definition) == settings
    else:
        write(definition, settings)

    fits, reused, table, variety = {}, {}, [], []
    for fold, held in enumerate(FOLDS):
        bank = []
        for seed in SEEDS:
            budget.SEED = seed
            ends, times = LARGE / str(seed), TIMES / str(seed)
            data = pools(block, checked(ends, "source_counts.csv"), checked(times, "temporal_source.csv"), fold)
            assert not set(data[-1]["rows"].group) & set(held)
            nets = []
            for name, p in zip(NAMES, data):
                key = f"{seed}/{fold}/{name}"
                if seed == 42 and name == "middle_signed":
                    known = OOF / "42"
                    loc = known / "outer" / str(fold) / name
                    assert sha_file(loc / "receipt.json") == read_json(known / "receipt.json")["outer_models"][f"{fold}/{name}"]
                    net = budget.restore(loc, 960)
                    receipt = sha_file(loc / "receipt.json")
                else:
                    net, receipt = known_model(fold, name, p, seed, OUT / "additional" / str(seed), sha_file(definition))
                target = fits if seed != 42 and name == "middle_signed" else reused
                target[key] = receipt
                nets.append(net)
            bank.append(nets)
        for scope, p, fields in zip(PANEL_NAMES, panels, encoded):
            _, idx = fold_arrays(p["rows"].to_dict("records"), held)
            points = torch.stack([torch.stack([predict(net, fields, idx, "solve_aligned") for net in nets]) for nets in bank])
            m = inputs(p, idx)
            names = p["rows"].iloc[idx][KEYS]
            for i, seed in enumerate(SEEDS):
                same_seed = points[i]
                different = torch.stack([points[(i + j) % len(SEEDS), j] for j in range(len(NAMES))])
                for case, selected in zip(("diverse_times", "diverse_times_seeds"), (same_seed, different)):
                    result = selected.mean(dim=0)
                    table.extend(emit(result, m, case, seed, scope, fold))
                    error = selected - m.target.unsqueeze(0)
                    div = (selected - result).square().mean((0, 2, 3, 4, 5))
                    diff = error.square().mean((0, 2, 3, 4, 5)) - (result-m.target).square().mean((1, 2, 3, 4))
                    assert torch.allclose(diff, div, atol=4e-8, rtol=.001)
                    variety.append(names.assign(scope=scope, fold=fold, seed=seed, arm=case, diversity_mse=div.numpy()))
            for case, selected in zip(("diverse_seeds", "nine_readouts"), (points[:, 2], points.flatten(0, 1))):
                mean = selected.mean(dim=0)
                table.extend(emit(mean, m, case, 42, scope, fold))
                div = (selected - mean).square().mean((0, 2, 3, 4, 5))
                variety.append(names.assign(scope=scope, fold=fold, seed=42, arm=case, diversity_mse=div.numpy()))
        print(fold, "equal-readout-count forecasts complete", flush=True)
    raw = pd.DataFrame(table)
    raw = raw.assign(first=raw.mse.where(raw.lead.eq(1)), early5=raw.mse.where(raw.lead.le(5)),
                     late5=raw.mse.where(raw.lead.ge(16)))
    keys = ["scope", *KEYS, "arm", "seed"]
    assert not raw.duplicated(keys + ["lead"]).any() and raw.groupby(keys).lead.nunique().eq(20).all()
    score = OUT / "physical_leads.csv.gz"
    variance = OUT / "diversity.csv"
    raw.to_csv(score, index=False, compression=GZIP)
    pd.concat(variety, ignore_index=True).to_csv(variance, index=False)
    assert len(fits) == 6
    write(OUT / "receipt.json", dict(definition=sha_file(definition), updated_models=fits, reused_models=reused,
          updates=len(fits) * 960, new_native_denoises=0, new_confirmation_opened=0,
          products={p.name: sha_file(p) for p in (score, variance)}))


if __name__ == "__main__":
    run()
