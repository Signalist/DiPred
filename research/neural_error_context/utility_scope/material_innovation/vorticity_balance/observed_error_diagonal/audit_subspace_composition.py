"""Pair the same two frozen output-space heads and check their actual dynamic effect."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file
from audit_free_increments import diagnostics
from data_band import MatchedWindows
from diagonal_model import prepare
from fit_diagonal_correction import AUX, ROOT, aux
from fit_dictionary import BASIS, COVERAGE, EXPERTS, batches
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_predictor_span import project
from fit_subspaces import OUT as SUBSPACES, load, predict
from hidden_cache import HiddenArchive
from physical_scores import fit_scores
from ridge_data import FOLDS
from score_components import checked
from score_external import GZIP
from score_supervised import later_only
from train_prefix import configure

OUT = ROOT / "subspace_composition"


@torch.inference_mode()
def run():
    bank, archive = MatchedWindows(), HiddenArchive()
    coverage, basis, expert, auxiliary = map(verify, (COVERAGE, BASIS, EXPERTS, AUX))
    fit = verify(SUBSPACES)
    OUT.mkdir(exist_ok=True)
    raw, signed = [], []
    for fold in range(len(FOLDS)):
        _, _, _, held = batches(bank, archive, fold, coverage, basis, expert)
        prefix = aux(fold, auxiliary)
        models, modes = [], ("span_trained", "orthogonal_trained")
        for mode in modes:
            key = f"{fold}/{mode}"
            path = SUBSPACES / key
            assert fit["fits"][key] == sha_file(path / "receipt.json")
            models.append(load(path, 480))
        for panel, item, base in held:
            packet = prepare(item, prefix)
            span, orth = [predict(net, packet, key)[1] for key, net in zip(modes, models)]
            error = panel.data["y"]-base
            product = (span*orth).mean((1, 2, 3, 4))
            assert product.abs().max() < 2e-7
            u = item.base.fine.data
            a, b = u.direction, u.native-u.centers[:, 1]
            drift = project(orth-orth.mean(2, keepdim=True), a, b)
            offset = project(orth.mean(2, keepdim=True).expand_as(orth), a, b)
            torch.testing.assert_close(drift+offset, orth, rtol=5e-4, atol=2e-6)
            alternatives = dict(span_plus_orth=span+orth, span_plus_demeaned_orth=span+drift,
                                span_plus_mean_orth=span+offset)
            for name, action in alternatives.items():
                records(raw, panel, fold, name, 480, 42, (base+action).cpu())
                diagnostics(signed, panel, name, fold, error, action)
    physical = with_columns(pd.DataFrame(raw))
    terms = pd.concat(signed, ignore_index=True)
    physical.to_csv(OUT / "physical_leads.csv.gz", index=False, compression=GZIP)
    terms.to_csv(OUT / "signed_leads.csv.gz", index=False, compression=GZIP)
    base = checked(SUBSPACES, "physical_leads.csv.gz")
    table = pd.concat((physical, base[base.arm.eq("span_trained")]), ignore_index=True)
    pairs = [(name, "span_trained") for name in sorted(set(physical.arm))]
    metrics = pd.concat((fit_scores(table, pairs, [480]), later_only(table, pairs).query("checkpoint==480")),
                        ignore_index=True)
    metrics.to_csv(OUT / "paired.csv", index=False)
    np.testing.assert_allclose(terms.reference_mse-terms.twice_alignment+terms.action_energy, terms.corrected_mse,
                               rtol=3e-6, atol=2e-9)
    save_receipt(OUT, "receipt.json", source=bank.provenance, code=sha_file(Path(__file__)),
                 subspaces=sha_file(SUBSPACES / "receipt.json"), new_native_denoises=0, new_confirmation_opened=0)
    print(metrics.query("view=='full' and rate==0 and metric in ['mse','dynamic','lag1','lag4']")[
        ["scope", "arm", "metric", "effect_pct", "group_lo", "group_hi"]].round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
