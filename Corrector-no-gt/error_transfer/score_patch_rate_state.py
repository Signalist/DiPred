"""Compare the integrated increment, matched latent update, and pointwise recurrence."""
import argparse
import copy
import json

import pandas as pd
import torch

from flow import Native, sha
from .data import Episodes
from .local_pulse_credit import Trajectory
from .patch_coefficient_state import RANK
from .patch_rate_state import ARMS, TAG, load_rate
from .score_patch_tracking import summarize, tracking_metrics
from .score_signed_field import evaluate
from .train_signed_field import R, partitions
from .unbounded_patch_point import TAG as PREVIOUS, load_spatial

COMPARISONS = (
    ("rate_spatial", "latent_spatial"), ("rate_spatial", "rate_point"),
    ("rate_spatial", "edited_latent"), ("rate_spatial", "edited_point"),
    ("rate_spatial", "wide_simple"), ("rate_spatial", "simple"),
    ("rate_spatial", "free_spatial"), ("rate_spatial", "free_point"),
    ("latent_spatial", "wide_simple"), ("rate_point", "wide_simple"),
)
KEYS = ["condition", "file", "origin", "t"]


def audit_gradient(native, net, sample):
    prefix = sample[:, :, :20].contiguous()
    with Trajectory(native) as trace:
        previous, _ = trace.issue(net, None, prefix, 0)
        issued, _ = trace.issue(net, None, previous, 20)
        error = (issued - sample[:, :, 40:60]).square().mean()
        history, update = torch.autograd.grad(error, (previous, net.cell.proposal.weight))
    measurements = dict(previous_publication_gradient=history.norm().item(),
                        level_proposal_gradient=update[:RANK].norm().item(),
                        rate_proposal_gradient=update[RANK:].norm().item())
    assert trace.calls == 8 and all(value > 0. for value in measurements.values())
    return dict(**measurements, calls=trace.calls)


def run(seeds):
    native = Native()
    dev = Episodes("dipred", "dev")
    _, held = partitions(Episodes("dipred", "fit"))
    for seed in seeds:
        nets, budget = {}, {}
        for arm in ARMS:
            nets[arm], budget[arm] = load_rate(arm, seed)
        _, budget["free_spatial"] = load_spatial(seed)
        for key in ("schedule", "calls", "steps", "batch", "held", "fit_files", "parameters", "backbone", "code"):
            assert all(entry[key] == budget["rate_spatial"][key] for entry in budget.values()), key
        for name, setting in (("edited_latent", "latent_spatial"), ("edited_point", "rate_point")):
            net = copy.copy(nets["rate_spatial"])
            net.arm = setting
            nets[name] = net
        gradient = audit_gradient(native, nets["rate_spatial"], dev.load(dev.cases(400, "dev")[:1], 40))
        measures = tracking_metrics(nets["rate_spatial"].basis)
        previous = R / f"{PREVIOUS}_{seed}_windows.csv.gz"
        reference = pd.read_csv(previous)
        reference = reference.query('dataset!="historical" and arm in ["free_spatial","free_point","wide_simple","simple","no_corrector"]')
        results = []
        for role, panel, horizon, dataset in (("source_selection", "paired400", 400, held),
                                              ("development", "paired400", 400, dev),
                                              ("development", "long800", 800, dev)):
            cases = dataset.cases(horizon, "dev")
            anchors = reference.query('dataset==@role and panel==@panel and arm=="free_spatial"')
            anchors = anchors.set_index(KEYS).sort_index().index
            for arm, net in nets.items():
                rows = evaluate(native, net, dataset, cases, horizon, arm, extra_metrics=measures)
                assert rows.set_index(KEYS).sort_index().index.equals(anchors)
                results.append(rows.assign(dataset=role, panel=panel, seed=seed))
            print(seed, role, panel, len(cases), flush=True)
        novel = pd.concat(results, ignore_index=True)
        output = R / f"{TAG}_{seed}_windows.csv.gz"
        pd.concat([reference, novel], ignore_index=True).to_csv(output, index=False)
        (R / f"{TAG}_{seed}_audit.json").write_text(
            json.dumps(dict(reference=sha(previous), windows=sha(output), train=budget, gradient=gradient,
                            new_sample_denoiser_calls=len(novel) * 4), indent=2) + "\n"
        )
    summarize(seeds, TAG, COMPARISONS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 7])
    args = parser.parse_args()
    if args.summary:
        summarize(args.seeds, TAG, COMPARISONS)
    else:
        run(args.seeds)
