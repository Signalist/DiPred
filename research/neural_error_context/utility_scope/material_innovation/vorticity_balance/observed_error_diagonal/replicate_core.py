"""Repeat the strongest attribution comparisons at fixed informative seeds."""

import argparse
from pathlib import Path

import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from data_band import MatchedWindows
from diagonal_model import ARMS, predict, prepare
from fit_diagonal_correction import AUX, ROOT, SHELF, aux, load, train
from fit_dictionary import BASIS, COVERAGE, EXPERTS, STEPS, batches
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_query_controls import MODES, OUT as QUERIES, build
from hidden_cache import HiddenArchive
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

OUT = ROOT / "replication"
LABELS = (ARMS[0], ARMS[3], *MODES)


def run(seed):
    bank, archive = MatchedWindows(), HiddenArchive()
    coverage, reference, experts, auxiliary = map(verify, (COVERAGE, BASIS, EXPERTS, AUX))
    out = OUT / str(seed)
    out.mkdir(parents=True, exist_ok=True)
    schema = out / "definition.json"
    identity = dict(original=sha_file(SHELF / "42" / "receipt.json"), controls=sha_file(QUERIES / "receipt.json"),
                    source=bank.provenance, seed=seed, steps=list(STEPS), arms=list(LABELS),
                    code=sha_file(Path(__file__)), protocol=sha_file(ROOT / "REPLICATION.md"))
    if not schema.exists():
        write(schema, identity)
    assert read_json(schema) == identity
    raw, fits = [], {}
    for fold in range(len(FOLDS)):
        pack, y, program, held = batches(bank, archive, fold, coverage, reference, experts)
        model = aux(fold, auxiliary)
        inputs = prepare(pack, model)
        cases = [(p, prepare(item, model), forecast) for p, item, forecast in held]
        for arm in LABELS:
            variant = arm if arm in ARMS else ARMS[3]
            if arm in ARMS:
                source, samples = inputs, cases
            else:
                source = build(pack, model, arm)
                samples = [(p, build(item, model, arm), forecast) for p, item, forecast in held]
            path = out / str(fold) / arm
            train(path, source, y, program, samples, variant, seed, sha_file(schema))
            fits[f"{fold}/{arm}"] = sha_file(path / "receipt.json")
            for step in STEPS:
                fitted = load(path, step)
                for panel, item, _ in samples:
                    point = predict(fitted, item, variant)[0]
                    records(raw, panel, fold, arm, step, seed, point.cpu())
            print(f"seed {seed} fold {fold} {arm} complete", flush=True)
    with_columns(pd.DataFrame(raw)).to_csv(out / "physical_leads.csv.gz", index=False, compression=GZIP)
    save_receipt(out, "receipt.json", definition=sha_file(schema), updates=480*len(fits), fits=fits,
                 new_native_denoises=0, new_confirmation_opened=0)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed", choices=(7, 109), required=True, type=int)
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run(cli.parse_args().seed)
