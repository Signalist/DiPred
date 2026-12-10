"""Change the conditioning, while preserving each observed directional span."""

from dataclasses import replace
from pathlib import Path

import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from data_band import MatchedWindows
from dictionary_head import predict
from fit_dictionary import BASIS, COVERAGE, EXPERTS, OUTPUT, ROOT, STEPS, batches, fit, restore
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from hidden_cache import HiddenArchive
from physical_scores import fit_scores
from ridge_data import FOLDS
from run_innovations import read_json
from score_components import checked
from score_external import GZIP
from train_prefix import configure

OUT = ROOT / "whitened"
MODES = ("signed_dictionary", "motion_dictionary")
RIDGE = .08


@torch.no_grad()
def whiten(field):
    n = len(field)
    library = field.reshape(n, 2, 6, 8, 4, 16, 4).permute(0, 3, 5, 1, 4, 6, 2)
    basis = library.reshape(n, 8, 16, 32, 6).double()
    gram = basis.mT @ basis / 16
    values, vectors = torch.linalg.eigh(gram)
    scale = (values.clamp_min(0)+RIDGE).rsqrt()
    transform = (vectors*scale.unsqueeze(-2)) @ vectors.mT
    changed = basis @ transform
    post = torch.linalg.eigvalsh(changed.mT @ changed / 16)
    usable = values[..., -1] > .5
    assert usable.any() and torch.isfinite(changed).all()
    dense = values[..., 0] > 1e-6
    scale_ratio = torch.where(dense, (values[..., -1]+RIDGE)/(values[..., 0]+RIDGE), 0)
    post_ratio = torch.where(dense, (post[..., -1]+RIDGE)/(post[..., 0]+RIDGE), 0)
    assert (post_ratio <= scale_ratio + 1e-8).all()
    summary = dict(active_tiles=int(usable.sum()), full_rank_tiles=int(dense.sum()),
                   median_min_eigen=float(values[..., 0][usable].median()),
                   median_max_eigen=float(values[..., -1][usable].median()),
                   median_max_eigen_after=float(post[..., -1][usable].median()),
                   median_regularized_condition=float(scale_ratio[dense].median()) if dense.any() else None,
                   median_regularized_condition_after=float(post_ratio[dense].median()) if dense.any() else None)
    fields = changed.reshape(n, 8, 16, 2, 4, 4, 6).permute(0, 3, 6, 1, 4, 2, 5)
    fields = fields.reshape_as(field).to(field)
    # Verify the support change is an invertible linear map in physical tile space.
    rebuilt = changed @ ((vectors/scale.unsqueeze(-2)) @ vectors.mT)
    torch.testing.assert_close(rebuilt, basis, atol=2e-12, rtol=2e-11)
    return fields, summary


def transform(item, stats, fold, role):
    output = list(item.direction)
    for slot, name in enumerate(MODES):
        output[slot], info = whiten(output[slot])
        stats.append(dict(arm=name, fold=fold, role=role, **info))
    return replace(item, direction=tuple(output))


def run():
    OUT.mkdir(exist_ok=True)
    bank, archive = MatchedWindows(), HiddenArchive()
    coverage, basis, experts = map(verify, (COVERAGE, BASIS, EXPERTS))
    base = OUTPUT / "42"
    refs = checked(base, "physical_leads.csv.gz")
    definition = OUT / "definition.json"
    config = dict(base=sha_file(base / "receipt.json"), source=bank.provenance, ridge=RIDGE,
                  code=sha_file(Path(__file__)), protocol=sha_file(ROOT / "WHITENING.md"), seed=42,
                  budget=list(STEPS), arms=list(MODES))
    if definition.exists():
        assert read_json(definition) == config
    else:
        write(definition, config)
    raw, stats, receipts = [], [], {}
    for fold in range(len(FOLDS)):
        train, y, order, held = batches(bank, archive, fold, coverage, basis, experts)
        train = transform(train, stats, fold, "training")
        held = [(panel, transform(item, stats, fold, panel.scope), issued) for panel, item, issued in held]
        for mode in MODES:
            loc = OUT / str(fold) / mode
            fit(loc, train, y, order, held, mode, 42, sha_file(definition))
            receipts[f"{fold}/{mode}"] = sha_file(loc / "receipt.json")
            for step in STEPS:
                model = restore(loc, step)
                for panel, item, _ in held:
                    values = predict(model, item, mode)[0].cpu()
                    records(raw, panel, fold, f"whitened_{mode}", step, 42, values)
            print(f"whitened {mode} fold {fold} complete", flush=True)
    data = with_columns(pd.DataFrame(raw))
    data.to_csv(OUT / "physical_leads.csv.gz", index=False, compression=GZIP)
    pd.DataFrame(stats).to_csv(OUT / "conditioning.csv", index=False)
    pairs = [(f"whitened_{arm}", target) for arm in MODES for target in (arm, "issued")]
    pairs += [("whitened_signed_dictionary", "whitened_motion_dictionary")]
    scores = fit_scores(pd.concat((data, refs), ignore_index=True), pairs, STEPS)
    scores.to_csv(OUT / "paired.csv", index=False)
    save_receipt(OUT, "receipt.json", definition=sha_file(definition), fits=receipts, updates=480*len(receipts),
                 new_native_denoises=0, new_confirmation_opened=0)
    print(scores.query("view=='full' and rate==0 and metric=='mse' and checkpoint==480")[
        ["scope", "arm", "reference", "effect_pct", "group_lo", "group_hi"]
    ].round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
