"""Train matched fine queries on fixed strong forecasts and complete physical targets."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from data_band import MatchedWindows
from fine_query import ARMS, design
from fit_actual_predictors import ROOT as ACTUAL, input_bundle, paired_program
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
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "fine_fit"


def run(smoke):
    bank, archive = MatchedWindows(), HiddenArchive()
    root = ARTIFACTS
    definition = root / "definition.json"
    ident = dict(source=bank.provenance, native=sha_file(RECORD/"receipt.json"), seed=42,
                 definitions={str(path.relative_to(ROOT.parent)): sha_file(path) for path in
                              (ACTUAL/"fit_actual_predictors.py", ACTUAL/"fit_predictor_span.py",
                               ROOT/"fine_query.py", ROOT/"fit_fine_query.py", ROOT/"FINE_QUERY.md",
                               SPAN/"42_480"/"receipt.json")},
                 arms=list(ARMS), budget=480, steps=list(STEPS))
    if not smoke:
        root.mkdir(exist_ok=True)
        if not definition.exists():
            write(definition, ident)
        assert read_json(definition) == ident
    output, utility, fits = [], [], {}
    for fold in range(len(FOLDS)):
        measured, _, targets, match, _, cutoff, *_ = bank.fold(fold)
        base, proxy = strategy("measured", fold, 42, cutoff)
        experts = [load(path/str(fold)/"pair_mse", 960) for path in (NATIVE_FITS, HISTORY_FITS)]
        coef = coefficients(fold)
        selected = matched_ids(match, len(measured.data["rows"]))["measured"]
        x = input_bundle(measured, selected, archive, base, proxy, experts, coef, fold)
        y = measured.data["y"][selected]
        train_cases = design(x, verify=True)
        meta = measured.data["rows"].iloc[selected]
        program = paired_program(meta, read_json(ORDER/str(fold)/"direct_moment"/"order.json"))
        if smoke:
            with TemporaryDirectory() as work:
                for arm, packed in train_cases.items():
                    train(Path(work)/arm, packed, y, program[:5], [], "inverse_span", None)
            print("Matched fine queries passed zero-init, optimizer and explicit Native detail checks", flush=True)
            return
        seen = set(tensor_keys(measured.data["x"][selected]))
        held = {name: [] for name in ARMS}
        for panel in targets:
            assert seen.isdisjoint(tensor_keys(panel.data["x"]))
            legal = input_bundle(panel, slice(None), archive, base, proxy, experts, coef)
            parts = design(legal)
            records(output, panel, fold, "frozen", 0, 42, legal.centers[:, 0].cpu())
            for name, packed in parts.items():
                held[name].append((panel, packed))
        for arm in ARMS:
            out = root/str(fold)/arm
            train(out, train_cases[arm], y, program, held[arm], "inverse_span", sha_file(definition))
            fits[f"{fold}/{arm}"] = sha_file(out/"receipt.json")
            for step in STEPS:
                model = restore(out, step)
                for panel, fields in held[arm]:
                    value, delta = predict(model, fields, 0, "inverse_span")
                    records(output, panel, fold, arm, step, 42, value.cpu())
                    if step == 480:
                        signed_rows(utility, panel, arm, "source_inverse", fold, 42, step, value.cpu(), delta.cpu())
            print(f"Fold {fold} {arm} complete", flush=True)
    scores = with_columns(pd.DataFrame(output))
    keys = ["scope", "file", "boundary", "rate", "arm", "seed", "checkpoint"]
    assert not scores.duplicated(keys+["lead"]).any() and scores.groupby(keys).lead.nunique().eq(20).all()
    scores.to_csv(root/"physical_leads.csv.gz", index=False, compression=GZIP)
    pd.DataFrame(utility).to_csv(root/"signed_utility.csv.gz", index=False, compression=GZIP)
    save_receipt(root, "receipt.json", definition=sha_file(definition), fits=fits, updates=480*len(fits),
                 new_native_denoises=0, new_confirmation_opened=0)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--smoke", action="store_true")
    args = cli.parse_args()
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run(args.smoke)
