"""Locate early-frame degradation before and after the fixed whole-window projection."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file
from audit_free_increments import diagnostics
from data_band import MatchedWindows
from dynamic_model import predict
from fit_diagonal_correction import AUX, aux
from fit_dictionary import BASIS, COVERAGE, EXPERTS, batches
from fit_dynamics import OUT as TRAINED, ROOT, SPAN, load, prepare_input, span_head
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from hidden_cache import HiddenArchive
from physical_scores import fit_scores
from ridge_data import FOLDS
from score_actual_transfer import anchor_parity
from score_components import checked
from score_external import GZIP
from score_supervised import later_only
from train_prefix import configure

OUT = ROOT / "projection_components"


class Unprojected:
    def project(self, value, ids, mean_free=True):
        return value


@torch.inference_mode()
def decompose(model, item):
    mode = "exact_recurrent"
    proposed = predict(model, replace(item, projector=Unprojected()), mode)[1]
    ids = torch.arange(len(item), device=item.base.device)
    eligible = item.projector.project(proposed, ids, mean_free=False)
    corrected = item.projector.project(proposed, ids)
    torch.testing.assert_close(corrected, predict(model, item, mode)[1], rtol=2e-5, atol=4e-8)
    return proposed, eligible, corrected


def run():
    bank, archive = MatchedWindows(), HiddenArchive()
    coverage, basis, expert, auxiliary, span = map(verify, (COVERAGE, BASIS, EXPERTS, AUX, SPAN))
    out = TRAINED / "42"
    fit = verify(out)
    OUT.mkdir(exist_ok=True)
    labels = ("raw_increment", "frame_orthogonal", "exact_recurrent")
    physical, component = [], []
    for fold in range(len(FOLDS)):
        _, _, _, hold = batches(bank, archive, fold, coverage, basis, expert)
        prefix, anchor = aux(fold, auxiliary), span_head(fold, span)
        path = out / str(fold) / "exact_recurrent"
        assert sha_file(path / "receipt.json") == fit["fits"][f"{fold}/exact_recurrent"]
        model = load(path, 480)
        for panel, fields, _ in hold:
            item = prepare_input(fields, prefix, anchor)
            proposal, frame, joint = decompose(model, item)
            error = panel.data["y"]-item.base
            records(physical, panel, fold, "span_anchor", 0, 42, item.base.cpu())
            for name, update in zip(labels, (proposal, frame, joint)):
                records(physical, panel, fold, name, 0, 42, (item.base+update).cpu())
            error, proposal, frame, joint = [x.double() for x in (error, proposal, frame, joint)]
            diagnostics(component, panel, "frame_projection", fold, error-proposal, frame-proposal)
            diagnostics(component, panel, "window_mean_projection", fold, error-frame, joint-frame)
        print(f"fold {fold} fixed-weight decomposition complete", flush=True)
    values = with_columns(pd.DataFrame(physical))
    prior = checked(out, "physical_leads.csv.gz").query("checkpoint==480 or arm=='span_anchor'")
    for k in ("span_anchor", "exact_recurrent"):
        anchor_parity(values, prior, k, k)
    values.to_csv(OUT / "physical_leads.csv.gz", index=False, compression=GZIP)
    raw = pd.concat(component, ignore_index=True)
    np.testing.assert_allclose(raw.reference_mse-raw.twice_alignment+raw.action_energy, raw.corrected_mse,
                               rtol=3e-6, atol=2e-9)
    raw.to_csv(OUT / "signed_leads.csv.gz", index=False, compression=GZIP)
    pairs = [(k, "span_anchor") for k in labels]
    pairs += [("frame_orthogonal", "raw_increment"), ("exact_recurrent", "frame_orthogonal")]
    table = pd.concat((fit_scores(values, pairs, [0]),
                       later_only(values, pairs).query("checkpoint==480").assign(checkpoint=0)), ignore_index=True)
    table.to_csv(OUT / "paired.csv", index=False)
    save_receipt(OUT, "receipt.json", code=sha_file(Path(__file__)), fit=sha_file(out / "receipt.json"),
                 experimental_postprocessing=True, truth_assisted_weights=False, new_native_denoises=0,
                 new_confirmation_opened=0)
    disp = table.query("view=='full' and rate==0 and metric in ['mse', 'first', 'dynamic']")
    print(disp[["scope", "arm", "reference", "metric", "effect_pct"]].round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
