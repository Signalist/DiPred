"""Perturb causal historical inputs and keep train-only same-Re donors."""

from collections import defaultdict

import torch

from research.corrector_spacetime_validation.outer import subset
from research.corrector_transfer_diagnosis.development import keyed_table
from research.corrector_window_study.data import tensor_sha

from .evaluate import checkpoint, forecast
from .model import design, historical_residual
from .protocol import OUT
from .scoring import paired

ARMS = ("CR-R-F1111", "CR-R-J4-cross-add", "CR-RP-F1111", "CR-RP-J4-cross-add")
POLICIES = ("correct", "zero", "reverse", "mask_last", "mask_last_two")


def donor_pairs(cases, training):
    source = defaultdict(list)
    for i, row in enumerate(training):
        source[row["re"]].append((row["start"], row["file"], i))
    for i, row in enumerate(cases):
        options = (r for r in source[row["re"]] if r[1] != row["file"])
        chosen = min(options, key=lambda r: (abs(r[0]-row["start"]), r[1], r[0]), default=None)
        if chosen is not None:
            yield i, chosen[2]


def masked(value, count):
    result = value.clone()
    result[:, :, -count:] = 0
    return result


@torch.inference_mode()
def interventions(study, view, train, methods, scope):
    data = view.data
    pairs = list(donor_pairs(data.cases, train.cases))
    rows, evidence = [], []
    groups = defaultdict(list)
    for i, row in enumerate(data.cases):
        groups[row["file"]].append(i)
    past = historical_residual(data.x, data.previous_p)
    ref = view.historical
    for i, j in pairs:
        target, donor = data.cases[i], train.cases[j]
        assert target["file"] != donor["file"] and target["re"] == donor["re"]
        evidence.append(dict(split=scope, target_file=target["file"], target_start=target["start"],
                             donor_file=donor["file"], donor_start=donor["start"], re=target["re"]))
    if not evidence:
        evidence = [dict(split=scope, status="no_exact_re_donor", windows=len(data.cases))]

    def forecast_errors(weights, branch, sample, history, reference):
        features = design(sample.x, sample.p, study.norm, view.scale, branch, history, reference)
        estimate = forecast(weights, features, view.scale)
        errors = (sample.p.double()+estimate.double()-sample.y.double()).square().mean((1, 3, 4))
        return errors, tensor_sha(estimate)

    def summarize(arm, weights, tag, actual, baseline, selected, digest):
        actual = torch.stack([actual[ids].mean(0) for ids in selected.values()]).cpu().numpy()
        baseline = torch.stack([baseline[ids].mean(0) for ids in selected.values()]).cpu().numpy()
        for i in range(20):
            output = paired(baseline[:, i], actual[:, i])
            rows.append(dict(scope=scope, arm=arm, policy=tag, lead=i+1, checkpoint=weights["sha256"],
                             prediction=digest, paired_windows=sum(map(len, selected.values())), total_windows=len(data.cases),
                             variant_mse=float(actual[:, i].mean()), correct_mse=float(baseline[:, i].mean()),
                             correct_benefit=output["gain"], lower=output["lower"], upper=output["upper"]))

    for arm in ARMS:
        branch = methods[arm]["specification"]["branch"]
        weights = checkpoint(methods[arm], 6000)
        variants = ((past, ref), (torch.zeros_like(past), torch.zeros_like(ref)), (past.flip(2), ref.flip(2)),
                    (masked(past, 1), masked(ref, 1)), (masked(past, 2), masked(ref, 2)))
        baseline, clean_digest = forecast_errors(weights, branch, data, past, ref)
        summarize(arm, weights, "correct", baseline, baseline, groups, clean_digest)
        for tag, (history, reference) in zip(POLICIES[1:], variants[1:]):
            actual, digest = forecast_errors(weights, branch, data, history, reference)
            summarize(arm, weights, tag, actual, baseline, groups, digest)
        if pairs:
            indices, donors = map(list, zip(*pairs))
            sample = subset(data, indices)
            history = historical_residual(train.x[donors], train.previous_p[donors])
            actual, digest = forecast_errors(weights, branch, sample, history, train.historical_prediction[donors])
            selected = defaultdict(list)
            for i, row in enumerate(sample.cases):
                selected[row["file"]].append(i)
            summarize(arm, weights, "donor", actual, baseline[indices], selected, digest)
    keyed_table(OUT / f"history_interventions_{scope}.csv", rows)
    keyed_table(OUT / f"history_donors_{scope}.csv", evidence)
