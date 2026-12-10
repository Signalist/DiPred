"""Refit an observation-centered physical state under the archived residual operator."""

from fit_driven import BASE, OUT as DRIVEN, evaluation_inputs, restore, training_inputs

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from boundary_edges import Fold
from data_band import MatchedWindows
from driven_state import predict
from edge_state import expand
from episode_model import coarse
from fit_age_probe import OUT as AGE, check_pair, source_observation
from fit_common_coordinate import METHODS, OUT as PRIOR, NormalEquations, accumulate, feature_field, phases
from fit_dictionary import BASIS, COVERAGE, EXPERTS, batches
from fit_edges import OUT as EDGE
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pairs import AUX, auxiliary
from frozen_blend import weights
from frozen_reference import FrozenReference, reference_receipts
from hidden_cache import RECORD, HiddenArchive
from physical_fields import KEYS, SCOPES
from physical_scores import fit_scores
from probe_innovations import apply, recursive, truth_target
from probe_transition import execute
from ridge_data import FOLDS
from score_actual_transfer import anchor_parity
from score_components import checked
from score_external import GZIP
from support_age import compute
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "fit"
PHYSICAL = ("rollout_physical", "rollout_motion")
CENTERED = {arm: f"{arm}_centered" for arm in PHYSICAL}
REGISTER = (*METHODS, *CENTERED.values())


def read_models(table, fold, medium, example, width):
    selected = table[table.fold.eq(fold) & table.medium.eq(medium)]
    shapes = {"kernel": (2, 2, 3, 3), **{arm: (width, 2) for arm in METHODS}}
    results = {}
    for key, shape in shapes.items():
        block = selected[selected.kind.eq(key)].sort_values("index")
        assert block["index"].tolist() == list(range(np.prod(shape)))
        results[key] = example.new_tensor(block.weight.to_numpy()).reshape(shape)
    kernel = results.pop("kernel")
    return kernel, results


def fit(data, target, initial, support, meta, origin, archive, fold):
    kernels, models, coefficients = {}, {}, []
    for medium, whole in meta.groupby("medium"):
        example = feature_field(data, whole.index[:1].tolist(), support, "signed", slice(None))
        kernel, old = read_models(archive, fold, medium, example, example.size(1))
        problems = {name: NormalEquations(example) for name in METHODS}
        item_weight = (1 / whole.groupby("file").file.transform("size")).to_dict()
        for rate, rows in whole.groupby("rate"):
            ids = rows.index.tolist()
            weight = example.new_tensor([item_weight[i] for i in ids]).sqrt()
            ref = origin[ids]
            for phase in phases(rate):
                q = feature_field(data, ids, support, "signed", phase)
                motion = feature_field(data, ids, support, "motion", phase)
                base = data.anchor[ids][:, :, phase] - ref
                y = target[ids][:, :, phase] - ref
                seed = initial[ids][:, :, phase][:, :, :1]
                accumulate(problems, kernel, q, base, seed, y, weight, motion)
        centered = {arm: problem.solution(example) for arm, problem in problems.items()}
        for arm in ("readout_direct", "rollout_residual"):
            torch.testing.assert_close(centered[arm], old[arm], atol=4e-7, rtol=3e-4)
        replacement = {CENTERED[arm]: centered[arm] for arm in PHYSICAL}
        for arm, weight in replacement.items():
            bits = pd.DataFrame({"weight": weight.flatten().cpu().numpy()})
            coefficients.append(bits.assign(fold=fold, medium=medium, kind=arm, index=bits.index))
        kernels[medium], models[medium] = kernel, {**old, **replacement}
    return kernels, models, coefficients


def audit_translation(kernel, initial, piece, origin):
    k, start, driving, offset = (x.double() for x in (kernel, initial, piece, origin))
    original = recursive(k, start, driving)
    adjustment = offset - execute(k, offset)
    shifted = recursive(k, start - offset, driving - adjustment) + offset
    torch.testing.assert_close(original, shifted, atol=1e-12, rtol=1e-11)


def predict_fields(data, initial, support, meta, origin, kernels, models):
    emitted = {arm: torch.empty_like(data.anchor) for arm in REGISTER}
    for (medium, rate), rows in meta.groupby(["medium", "rate"]):
        ids = rows.index.tolist()
        k = kernels[medium]
        ref = coarse(origin[ids])
        for phase in phases(rate):
            signed = feature_field(data, ids, support, "signed", phase)
            motion = feature_field(data, ids, support, "motion", phase)
            point = data.anchor[ids][:, :, phase]
            base = coarse(point)
            center = base - ref
            seed = initial[ids][:, :, phase][:, :, :1]
            for arm in REGISTER:
                features = motion if arm in ("rollout_motion", CENTERED["rollout_motion"]) else signed
                piece = apply(features, models[medium][arm])
                if arm == "readout_direct":
                    correction = torch.cat((seed, piece), dim=2)
                elif arm == "rollout_residual":
                    correction = recursive(k, seed, piece)
                elif arm in PHYSICAL:
                    correction = recursive(k, base[:, :, :1] + seed, piece) - base
                    audit_translation(k, (base[:, :, :1] + seed)[:1], piece[:1], ref[:1])
                else:
                    correction = recursive(k, center[:, :, :1] + seed, piece) - center
                emitted[arm][ids, :, phase] = point + expand(correction)
    assert all(bool(x.isfinite().all()) for x in emitted.values())
    return emitted


def translation_energy(meta, data, target, origin, kernels, split, fold):
    output = []
    axes = (1, 2, 3, 4)
    for (medium, rate), rows in meta.groupby(["medium", "rate"]):
        ids = rows.index.tolist()
        k = kernels[medium]
        offset = coarse(origin[ids])
        bias = offset - execute(k, offset)
        for phase_index, phase in enumerate(phases(rate)):
            current = coarse(data.anchor[ids][:, :, phase])
            y = coarse(target[ids][:, :, phase])
            ref = truth_target(k, y - current, "innovation")
            absolute = truth_target(k, y, "innovation")
            centered = truth_target(k, y - offset, "innovation")
            torch.testing.assert_close(absolute - centered, bias.expand_as(absolute),
                                       atol=6e-7, rtol=1e-4)
            output.append(rows[KEYS].assign(
                fold=fold, medium=medium, split=split, phase=phase_index,
                bias_power=bias.square().mean(axes).cpu().numpy(),
                absolute_power=absolute.square().mean(axes).cpu().numpy(),
                centered_power=centered.square().mean(axes).cpu().numpy(),
                residual_power=ref.square().mean(axes).cpu().numpy(),
            ))
    return output


def score_source(meta, prediction, anchor, target, fold):
    scores = []
    for arm, point in {**prediction, BASE: anchor}.items():
        error = (point - target).square().mean((1, 3, 4)).cpu().numpy()
        scores.append(meta[KEYS].assign(
            fold=fold, medium=meta.medium, arm=arm, mse=error.mean(1),
            first=error[:, 0], early5=error[:, :5].mean(1), late5=error[:, -5:].mean(1),
        ))
    return scores


@torch.inference_mode()
def run():
    OUT.mkdir(exist_ok=True)
    archive_weights = checked(PRIOR, "weights.csv.gz")
    previous = checked(PRIOR, "physical_leads.csv.gz")
    prior = json.loads((PRIOR / "definition.json").read_text())
    frozen = DRIVEN / "42_240"
    anchors = checked(frozen, "physical_leads.csv.gz")
    roster = checked(EDGE / "42", "roster.csv.gz")
    source, archive = MatchedWindows(), HiddenArchive()
    coverage, basis, experts, aux = map(verify, (COVERAGE, BASIS, EXPERTS, AUX))
    baseline, model_ids = reference_receipts()
    combination = weights()
    assert prior["baseline"] == model_ids and prior["data"] == source.provenance
    definition = dict(
        code=sha_file(__file__), protocol=sha_file(ROOT / "PROTOCOL.md"),
        prior=sha_file(PRIOR / "receipt.json"), archive=sha_file(RECORD / "receipt.json"),
        initialization=sha_file(frozen / "receipt.json"), age=sha_file(AGE / "receipt.json"),
        source_roster=sha_file(EDGE / "42" / "receipt.json"), baseline=model_ids,
        data=source.provenance, arms=list(REGISTER), shared_step_s=.04,
        coordinate_origin="last observed velocity field",
    )
    stamp = OUT / "definition.json"
    write(stamp, definition)
    held, source_scores, weight_rows, translation, scheduling = [], [], [], [], []
    for fold in range(len(FOLDS)):
        start = perf_counter()
        bank = Fold(fold, source.fold(fold))
        item, target, _, panels = batches(bank, archive, fold, coverage, basis, experts)
        reference = FrozenReference(fold, baseline)
        short = auxiliary(fold, aux)["forward"]
        legal, meta = training_inputs(bank, fold, archive, item, target, reference.replay(item)[1],
                                      combination, short)
        previous_source = roster[roster.fold.eq(fold) & roster.split.eq("source")]
        x = source_observation(bank, previous_source, meta)
        assert 2 * check_pair(x, target, meta) == len(meta)
        support = compute(short, x, x.new_tensor(meta.rate.to_numpy()))
        init = restore(frozen / str(fold) / "driven_recurrent", 240)
        initial = coarse(predict(init, legal, "driven_recurrent")[1])
        origin = x[:, :, -1:]
        kernels, models, fitted = fit(legal, target, initial, support, meta, origin, archive_weights, fold)
        weight_rows.extend(fitted)
        emitted = predict_fields(legal, initial, support, meta, origin, kernels, models)
        source_scores.extend(score_source(meta, emitted, legal.anchor, target, fold))
        translation.extend(translation_energy(meta, legal, target, origin, kernels, "source", fold))
        del emitted
        for panel, inputs, measured_expert in panels:
            if panel.scope not in SCOPES:
                continue
            expert = measured_expert if panel.scope == SCOPES[0] else reference.replay(inputs)[1]
            legal, _, rows = evaluation_inputs(panel, inputs, fold, expert, combination, archive, short)
            x, y = panel.data["x"], panel.data["y"]
            assert set(meta.input_sha256).isdisjoint(rows.input_sha256)
            assert 2 * check_pair(x, y, rows) == len(rows)
            support = compute(short, x, x.new_tensor(rows.rate.to_numpy()))
            initial = coarse(predict(init, legal, "driven_recurrent")[1])
            origin = x[:, :, -1:]
            emitted = predict_fields(legal, initial, support, rows, origin, kernels, models)
            translation.extend(translation_energy(rows, legal, y, origin, kernels, "held", fold))
            for arm, field in emitted.items():
                records(held, panel, fold, arm, 1, 42, field.cpu())
            records(held, panel, fold, BASE, 0, 42, legal.anchor.cpu())
        elapsed = perf_counter() - start
        scheduling.append(dict(fold=fold, source_windows=len(meta), elapsed_s=elapsed, new_native_denoises=0))
        print(f"Fold {fold}: translated-coordinate fits, archived controls and source replay ({elapsed:.1f}s).",
              flush=True)
    values = with_columns(pd.DataFrame(held))
    for arm in (*METHODS, BASE):
        anchor_parity(values, previous, arm, arm)
    for a, b in CENTERED.items():
        anchor_parity(values[values.lead.eq(1)], values[values.lead.eq(1)], a, b)
    references = anchors[anchors.arm.isin(("pure_history", "native", "simple_refit", "dipred_expert"))]
    full = pd.concat((values, references), ignore_index=True)
    predictables = list(CENTERED.values())
    choices = [(a, b) for a in predictables for b in (
        BASE, "native", "pure_history", "simple_refit", "dipred_expert",
        "readout_direct", "rollout_residual", *PHYSICAL,
    )] + [tuple(predictables)]
    table = fit_scores(full, choices, (1,))
    values.to_csv(OUT / "physical_leads.csv.gz", index=False, compression=GZIP)
    pd.concat(source_scores, ignore_index=True).to_csv(OUT / "source_mse.csv.gz", index=False, compression=GZIP)
    pd.concat(weight_rows, ignore_index=True).to_csv(OUT / "weights.csv.gz", index=False, compression=GZIP)
    pd.concat(translation, ignore_index=True).to_csv(OUT / "translation_energy.csv.gz", index=False, compression=GZIP)
    pd.DataFrame(scheduling).to_csv(OUT / "budget.csv", index=False)
    table.to_csv(OUT / "paired.csv", index=False)
    save_receipt(OUT, "receipt.json", definition=sha_file(stamp), absolute_replay_verified=True,
                 invariant_refits_verified=True, initial_lead_parity_verified=True,
                 affine_coordinate_parity_verified=True, new_native_denoises=0, new_confirmation_opened=0)
    print(table.query('view=="full" and rate==0 and metric=="mse"')[
        ["scope", "arm", "reference", "effect_pct", "group_lo", "group_hi"]].round(4).to_string(index=False))


if __name__ == "__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
