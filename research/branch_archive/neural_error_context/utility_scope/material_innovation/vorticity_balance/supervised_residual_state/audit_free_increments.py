"""Compare the learned physical increment and angle-constrained deployment probes."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file
from data_band import MatchedWindows
from fit_conditioned import metadata
from fit_dictionary import BASIS, COVERAGE, EXPERTS, OUTPUT, STEPS, batches
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_supervised import ROOT, fixed_probe
from fit_terminal import OUT, features, restore
from hidden_cache import HiddenArchive
from physical_scores import fit_scores
from ridge_data import FOLDS
from score_components import checked
from score_decoder import fit_table
from score_dictionary import NAMES, curves
from score_medium import METRICS, phases
from score_supervised import later_only
from score_window import assert_common
from score_external import GZIP
from state_model import project_state
from terminal_state import ARMS, infer
from train_prefix import configure

NAMES.update(free_terminal_aligned_current="Free terminal increment",
             free_terminal_mispaired_current="Free mispaired increment",
             free_terminal_physical_current="Free physical-query increment")


def diagnostics(store, panel, name, fold, residual, delta):
    meta = panel.data["rows"][["file", "group", "boundary", "rate"]].reset_index(drop=True)
    key = meta.loc[meta.index.repeat(20)].reset_index(drop=True)
    terms = [(residual.square()), (2*residual*delta), delta.square(), (residual-delta).square()]
    for k, field in zip(("reference_mse", "twice_alignment", "action_energy", "corrected_mse"), terms):
        key[k] = field.mean((1, 3, 4)).cpu().numpy().reshape(-1)
    store.append(key.assign(scope=panel.scope, arm=name, fold=fold, lead=np.tile(np.arange(1, 21), len(meta))))


@torch.inference_mode()
def run():
    out = ROOT / "free_increments"
    out.mkdir(exist_ok=True)
    data, archive = MatchedWindows(), HiddenArchive()
    coverage, standard, experts = map(verify, (COVERAGE, BASIS, EXPERTS))
    models = verify(OUT)
    raw, signed, ledger = [], [], []
    for fold in range(len(FOLDS)):
        _, _, _, held = batches(data, archive, fold, coverage, standard, experts)
        weights = []
        for arm in ARMS:
            path = OUT / str(fold) / arm
            assert sha_file(path / "receipt.json") == models["fits"][f"{fold}/{arm}"]
            weights.append(restore(path, 480))
        for panel, item, p in held:
            medium = "measured" if panel.scope.startswith("measured") else "numerical"
            rows = metadata(panel, slice(None), medium)
            views = features(archive, panel.data["x"], rows, item, ledger, fold, panel.scope)
            error = panel.data["y"]-p
            ids = torch.arange(len(item), device=p.device)
            for name, model, view in zip(ARMS, weights, views):
                state = infer(model, item, view)
                previous = torch.cat((torch.zeros_like(state[:, :, :1]), state[:, :, :-1]), dim=2)
                for tag, increment in (("current", state), ("previous", project_state(item, ids, previous))):
                    method = f"free_{name}_{tag}"
                    records(raw, panel, fold, method, 480, 42, (p+increment).cpu())
                    diagnostics(signed, panel, method, fold, error, increment)
                    if name == ARMS[0]:
                        angle = fixed_probe(item, state, p, tag)
                        diagnostics(signed, panel, f"angular_{tag}", fold, error, angle-p)
    physical = with_columns(pd.DataFrame(raw))
    physical.to_csv(out / "physical_leads.csv.gz", index=False, compression=GZIP)
    energy = pd.concat(signed, ignore_index=True)
    np.testing.assert_allclose(energy.reference_mse-energy.twice_alignment+energy.action_energy,
                               energy.corrected_mse, rtol=3e-6, atol=2e-9)
    energy.to_csv(out / "signed_leads.csv.gz", index=False, compression=GZIP)
    pd.concat(ledger, ignore_index=True).to_csv(out / "donors.csv.gz", index=False, compression=GZIP)
    locked = checked(OUTPUT / "42", "physical_leads.csv.gz").query("arm in ['issued','frozen']")
    prior, _, _, refs = fit_table()
    original = checked(OUT, "physical_leads.csv.gz")
    interest = ("native", "simple_refit", "native_neural", "history_neural", "source_lead_blend", "published_fforma6")
    baselines = prior[prior.arm.isin(interest)]
    merged = pd.concat((physical, locked, baselines, original), ignore_index=True)
    assert_common(merged)
    modes = sorted(set(physical.arm))
    pairs = [(m, r) for m in modes for r in ("issued", "frozen", *interest)]
    for tag in ("previous", "current"):
        main = f"free_{ARMS[0]}_{tag}"
        pairs += [(main, f"{ARMS[0]}_{tag}")]
        pairs += [(main, f"free_{k}_{tag}") for k in ARMS[1:]]
    pairs.append((f"free_{ARMS[0]}_previous", f"free_{ARMS[0]}_current"))
    steps = [STEPS[-1]]
    scores = pd.concat((fit_scores(merged, pairs, steps),
                        later_only(merged, pairs).query("checkpoint==480")), ignore_index=True)
    scores.to_csv(out / "paired.csv", index=False)
    file = phases(merged)
    file.to_csv(out / "file_scores.csv", index=False)
    file.groupby(["scope", "rate", "arm", "checkpoint"])[list(METRICS)].mean().to_csv(
        out / "absolute_scores.csv")
    curves(merged, out, 480, {"native", "issued", *(f"free_{a}_current" for a in ARMS)})
    save_receipt(out, "receipt.json", code=sha_file(Path(__file__)), spec=sha_file(ROOT / "FREE_INCREMENTS.md"),
                 fitted=sha_file(OUT / "receipt.json"), source=data.provenance,
                 baselines={str(p.relative_to(ROOT.parent)): sha_file(p / "receipt.json") for p in refs},
                 new_native_denoises=0, new_confirmation_opened=0)
    view = scores.query("view=='full' and rate==0 and metric=='mse' and checkpoint==480")
    cols = ["scope", "arm", "reference", "effect_pct", "group_lo", "group_hi"]
    print(view[view.reference.isin(("issued", *modes))][cols].round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
