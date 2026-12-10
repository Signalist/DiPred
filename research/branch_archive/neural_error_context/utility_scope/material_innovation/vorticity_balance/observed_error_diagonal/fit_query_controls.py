"""Compare free correction with history input and with a hidden explicit Native query."""

from dataclasses import replace
from pathlib import Path

import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from audit_free_increments import diagnostics
from data_band import MatchedWindows
from diagonal_model import ARMS, DiagonalFeatures, predict, prepare
from episode_model import UNIT, coarse
from fit_diagonal_correction import AUX, ROOT, SHELF, aux, load, train
from fit_dictionary import BASIS, COVERAGE, EXPERTS, STEPS, batches
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_observed_diagonal import TARGETS
from hidden_cache import HiddenArchive
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

OUT = ROOT / "query_controls"
MODES = ("observed_motion", "history_query")
DISAGREEMENT = ARMS[3]


@torch.no_grad()
def movement(item):
    past = coarse(item.base.fine.data.past)
    recent = past[:, :, TARGETS]
    difference = [recent-past[:, :, [t-k for t in TARGETS]] for k in (1, 2, 4)]
    fields = (torch.cat((recent, *difference), dim=1)/UNIT).asinh()
    zero = torch.zeros_like(recent)
    return DiagonalFeatures(item, fields, zero, zero)


def history_query(packet):
    fine = packet.original.base.fine
    q = fine.query
    actual = torch.cat((q[:, :12], q[:, 14:16], q[:, 14:]), dim=1)
    assert actual.shape == q.shape and torch.equal(actual[:, 14:], q[:, 14:])
    prepared = replace(packet.original.base, fine=replace(fine, query=actual))
    return replace(packet, original=replace(packet.original, base=prepared))


def build(item, prefix, mode):
    if mode == "observed_motion":
        return movement(item)
    return history_query(prepare(item, prefix))


def run():
    bank, archive = MatchedWindows(), HiddenArchive()
    coverage, basis, experts, auxiliary = map(verify, (COVERAGE, BASIS, EXPERTS, AUX))
    OUT.mkdir(exist_ok=True)
    definition = OUT / "definition.json"
    spec = dict(original=sha_file(SHELF / "42" / "receipt.json"), auxiliary=sha_file(AUX / "receipt.json"),
                code=sha_file(Path(__file__)), protocol=sha_file(ROOT / "ATTRIBUTION.md"),
                source=bank.provenance, seed=42, arms=list(MODES), steps=list(STEPS))
    if not definition.exists():
        write(definition, spec)
    assert read_json(definition) == spec
    raw, signed, fits = [], [], {}
    for fold in range(len(FOLDS)):
        pack, y, order, held = batches(bank, archive, fold, coverage, basis, experts)
        prefix = aux(fold, auxiliary)
        for mode in MODES:
            trainp = build(pack, prefix, mode)
            cases = [(panel, build(item, prefix, mode), p) for panel, item, p in held]
            path = OUT / str(fold) / mode
            train(path, trainp, y, order, cases, DISAGREEMENT, 42, sha_file(definition))
            fits[f"{fold}/{mode}"] = sha_file(path / "receipt.json")
            for step in STEPS:
                model = load(path, step)
                for panel, packet, p in cases:
                    v, delta = predict(model, packet, DISAGREEMENT)
                    records(raw, panel, fold, mode, step, 42, v.cpu())
                    if step == STEPS[-1]:
                        diagnostics(signed, panel, mode, fold, panel.data["y"]-p, delta)
            print(f"fold {fold} {mode} complete", flush=True)
    with_columns(pd.DataFrame(raw)).to_csv(OUT / "physical_leads.csv.gz", index=False, compression=GZIP)
    pd.concat(signed, ignore_index=True).to_csv(OUT / "signed_leads.csv.gz", index=False, compression=GZIP)
    save_receipt(OUT, "receipt.json", definition=sha_file(definition), fits=fits, updates=480*len(fits),
                 new_native_denoises=0, new_confirmation_opened=0)


if __name__ == "__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
