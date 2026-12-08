"""Fit equal-budget projected-context and matched residual heads on actual 20-to-20 windows."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from data_band import MatchedWindows
from fit_actual_predictors import ROOT as ACTUAL, check, input_bundle, paired_program
from fit_episode import strategy
from fit_hidden import signed_rows
from fit_horizon_state import save_receipt
from fit_joint_risk import HISTORY_FITS, NATIVE_FITS, ORDER
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pair_state import load
from fit_predictor_span import ROOT as SPAN, STEPS, predict, restore, train
from fit_residual_coordinates import coefficients
from hidden_cache import HiddenArchive, RECORD, tensor_keys
from medium_matching import matched_ids
from projected_context import ARMS, representations
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "fit"


def energies(rows, panel, fold, meta, energy):
    field = [q.mean(dim=1).cpu().tolist() for q in energy]
    for row, (raw, proj, move) in zip(meta[["file", "group", "boundary", "rate"]].to_dict("records"), zip(*field)):
        rows.append(dict(**row, scope=panel.scope, fold=fold, raw=raw, projected=proj, movement=move))


def run(smoke):
    bank, archive = MatchedWindows(), HiddenArchive()
    root = ARTIFACTS
    definition = root / "definition.json"
    source = SPAN / "42_480"
    ident = dict(source=bank.provenance, native=sha_file(RECORD/"receipt.json"),
                 definitions={str(path.relative_to(ROOT.parent)): sha_file(path) for path in
                              (ACTUAL/"fit_actual_predictors.py", ACTUAL/"fit_predictor_span.py",
                               ROOT/"projected_context.py", ROOT/"fit_projected_support.py", ROOT/"PROTOCOL.md",
                               source/"receipt.json")},
                 seed=42, arms=list(ARMS), budget=480, steps=list(STEPS))
    if not smoke:
        root.mkdir(exist_ok=True)
        if not definition.exists():
            write(definition, ident)
        assert read_json(definition) == ident
    traces, output, decomposition, fits = [], [], [], {}
    for fold in range(len(FOLDS)):
        measured, _, targets, match, _, cutoff, *_ = bank.fold(fold)
        base, proxy = strategy("measured", fold, 42, cutoff)
        experts = [load(path/str(fold)/"pair_mse", 960) for path in (NATIVE_FITS, HISTORY_FITS)]
        coef = coefficients(fold)
        selected = matched_ids(match, len(measured.data["rows"]))["measured"]
        x = input_bundle(measured, selected, archive, base, proxy, experts, coef, fold)
        y = measured.data["y"][selected]
        meta = measured.data["rows"].iloc[selected]
        check(x, y, meta)
        context, norms = representations(x, proxy, verify=True)
        program = paired_program(meta, read_json(ORDER/str(fold)/"direct_moment"/"order.json"))
        if smoke:
            with TemporaryDirectory() as work:
                for arm, support in context.items():
                    train(Path(work)/arm, support, y, program[:5], [], "inverse_span", None)
            print("True-window prefix, span, energy, zero-init and gradient checks passed", flush=True)
            return
        energies(traces, measured, fold, meta, norms)
        seen = set(tensor_keys(measured.data["x"][selected]))
        held = {arm: [] for arm in ARMS}
        for panel in targets:
            assert seen.isdisjoint(tensor_keys(panel.data["x"]))
            issued = input_bundle(panel, slice(None), archive, base, proxy, experts, coef)
            alternate, norms = representations(issued, proxy)
            record = panel.data["rows"]
            energies(traces, panel, fold, record, norms)
            records(output, panel, fold, "frozen", 0, 42, issued.centers[:, 0].cpu())
            for arm, support in alternate.items():
                held[arm].append((panel, support))
        for arm in ARMS:
            path = root / str(fold) / arm
            train(path, context[arm], y, program, held[arm], "inverse_span", sha_file(definition))
            fits[f"{fold}/{arm}"] = sha_file(path/"receipt.json")
            for step in STEPS:
                model = restore(path, step)
                for panel, issue in held[arm]:
                    value, delta = predict(model, issue, 0, "inverse_span")
                    records(output, panel, fold, arm, step, 42, value.cpu())
                    if step == 480:
                        signed_rows(decomposition, panel, arm, "source_inverse", fold, 42, step, value.cpu(), delta.cpu())
            print(f"Fold {fold} {arm} complete", flush=True)
    lead = with_columns(pd.DataFrame(output))
    keys = ["scope", "file", "boundary", "rate", "arm", "seed", "checkpoint"]
    assert not lead.duplicated(keys+["lead"]).any() and lead.groupby(keys).lead.nunique().eq(20).all()
    lead.to_csv(root/"physical_leads.csv.gz", index=False, compression=GZIP)
    pd.DataFrame(traces).to_csv(root/"observed_energy.csv.gz", index=False, compression=GZIP)
    pd.DataFrame(decomposition).to_csv(root/"signed_utility.csv.gz", index=False, compression=GZIP)
    save_receipt(root, "receipt.json", definition=sha_file(definition), fits=fits, updates=480*len(fits),
                 new_native_denoises=0, new_confirmation_opened=0)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--smoke", action="store_true")
    args = cli.parse_args()
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run(args.smoke)
