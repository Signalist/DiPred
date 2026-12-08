"""Compare local adjacent-frame transfers with the whole-window projection."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from audit_free_increments import diagnostics
from data_band import MatchedWindows
from dynamic_model import predict
from fit_diagonal_correction import AUX, aux
from fit_dictionary import BASIS, COVERAGE, EXPERTS, STEPS, batches
from fit_dynamics import OUT as DYNAMIC_FITS, ROOT, SPAN, load, prepare_input, span_head, train
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from hidden_cache import HiddenArchive, RECORD
from intersection import defect
from local_transfer import LinkProjector, paired_bases
from physical_scores import fit_scores
from ridge_data import FOLDS
from run_innovations import read_json
from score_actual_transfer import anchor_parity
from score_components import checked
from score_external import GZIP
from score_medium import METRICS, phases
from score_supervised import later_only
from score_window import assert_common
from train_prefix import configure

OUT = ROOT / "local_fits"
MODES = {
    "local_pair_recurrent": ("exact_recurrent", True),
    "local_pair_parallel": ("exact_parallel", True),
    "local_pair_mispaired": ("exact_mispaired", True),
    "global_difference_recurrent": ("exact_recurrent", False),
}


def legal_links(inputs, local):
    chart = inputs.projector
    return replace(inputs, projector=LinkProjector(chart, paired_bases(chart) if local else None))


def run(seed, smoke):
    bank, archive = MatchedWindows(), HiddenArchive()
    coverage, basis, experts, auxiliary, span = map(verify, (COVERAGE, BASIS, EXPERTS, AUX, SPAN))
    out = OUT / str(seed)
    definition = out / "definition.json"
    sources = ("LOCAL.md", Path(__file__).name, "local_transfer.py", "fit_dynamics.py", "dynamic_model.py",
               "intersection.py")
    inputs = dict(code={name: sha_file(ROOT / name) for name in sources}, source=bank.provenance,
                  cache=sha_file(RECORD / "receipt.json"), anchor=sha_file(SPAN / "receipt.json"),
                  schedule=sha_file(COVERAGE / "receipt.json"), reference=sha_file(EXPERTS / "receipt.json"),
                  support=sha_file(AUX / "receipt.json"), modes=list(MODES), seed=seed, stages=list(STEPS))
    if not smoke:
        out.mkdir(parents=True, exist_ok=True)
        if not definition.exists():
            write(definition, inputs)
        assert inputs == read_json(definition)
    raw, signed, fits = [], [], {}
    for fold in range(len(FOLDS)):
        original, y, order, held = batches(bank, archive, fold, coverage, basis, experts, held=not smoke)
        prefix, anchor = aux(fold, auxiliary), span_head(fold, span)
        original = prepare_input(original, prefix, anchor)
        baseline = [(panel, prepare_input(legal, prefix, anchor), p) for panel, legal, p in held]
        samples = torch.arange(8, device=y.device)
        for use_local in (True, False):
            source = legal_links(original, use_local)
            evaluators = [(p, legal_links(item, use_local), issued) for p, item, issued in baseline]
            output = source.projector.project(y[samples]-source.base[samples], samples)
            errors = defect(output, source.projector.bases[samples])
            assert max(errors) < 2e-7, errors
            print("fold", fold, "local", use_local, "projection errors", errors, flush=True)
            for name, (mode, local) in MODES.items():
                if use_local != local:
                    continue
                if smoke:
                    train(None, source, y, order[:5], [], mode, seed, None)
                    continue
                path = out / str(fold) / name
                train(path, source, y, order, evaluators, mode, seed, sha_file(definition))
                fits[f"{fold}/{name}"] = sha_file(path / "receipt.json")
                for step in STEPS:
                    model = load(path, step)
                    for panel, item, _ in evaluators:
                        issued, delta = predict(model, item, mode)
                        records(raw, panel, fold, name, step, seed, issued.cpu())
                        if step == STEPS[-1]:
                            diagnostics(signed, panel, name, fold, panel.data["y"]-item.base, delta)
                print("fold", fold, "seed", seed, name, "finished", flush=True)
        if smoke:
            return
        for panel, item, _ in baseline:
            records(raw, panel, fold, "span_anchor", 0, seed, item.base.cpu())
    rows = with_columns(pd.DataFrame(raw))
    rows.to_csv(out / "physical_leads.csv.gz", index=False, compression=GZIP)
    terms = pd.concat(signed, ignore_index=True).assign(seed=seed, checkpoint=480)
    terms.to_csv(out / "signed_leads.csv.gz", index=False, compression=GZIP)
    save_receipt(out, "receipt.json", definition=sha_file(definition), fits=fits, updates=len(fits)*STEPS[-1],
                 new_native_denoises=0, new_confirmation_opened=0)


def score(seed):
    path = OUT / str(seed)
    reference = DYNAMIC_FITS / "42"
    values = checked(path, "physical_leads.csv.gz")
    past = checked(reference, "physical_leads.csv.gz")
    anchor_parity(values, past, "span_anchor", "span_anchor")
    names = ("exact_recurrent", "exact_parallel", "issued_experts", "orthogonal_recurrent")
    data = pd.concat((values, past[past.arm.isin(names)]), ignore_index=True)
    assert_common(data)
    pairs = [(k, r) for k in MODES for r in (*names, "span_anchor")]
    pairs += [("local_pair_recurrent", k) for k in tuple(MODES)[1:]]
    table = pd.concat([fit_scores(data, pairs, STEPS), later_only(data, pairs)], ignore_index=True)
    target = ROOT / f"local_score_{seed}"
    target.mkdir(exist_ok=True)
    table.to_csv(target / "paired.csv", index=False)
    by_file = phases(data)
    by_file.to_csv(target / "file_scores.csv", index=False)
    by_file.groupby(["scope", "arm", "rate", "checkpoint"])[list(METRICS)].mean().to_csv(
        target / "absolute_scores.csv")
    signed = checked(path, "signed_leads.csv.gz")
    np.testing.assert_allclose(signed.reference_mse-signed.twice_alignment+signed.action_energy,
                               signed.corrected_mse, rtol=3e-6, atol=2e-9)
    save_receipt(target, "receipt.json", code=sha_file(__file__), local=sha_file(path / "receipt.json"),
                 anchor=sha_file(reference / "receipt.json"))
    pick = table.query("view=='full' and rate==0 and checkpoint==480 and reference=='span_anchor'")
    pick = pick[pick.metric.isin(("mse", "first", "dynamic", "lag1", "lag4"))]
    print(pick[["scope", "arm", "metric", "effect_pct", "group_lo", "group_hi"]].round(5).to_string(index=False),
          flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("smoke", "fit", "score"), nargs="?", default="fit")
    cli.add_argument("--seed", choices=(42, 7, 109), type=int, default=42)
    args = cli.parse_args()
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.stage == "score":
        score(args.seed)
    else:
        run(args.seed, args.stage == "smoke")
