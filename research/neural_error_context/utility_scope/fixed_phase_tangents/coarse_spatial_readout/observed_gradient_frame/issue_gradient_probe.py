"""Issue a fitted probe from an observed-only field packet."""

import argparse
from pathlib import Path

import torch

from fit_dynamic import setup
from fit_phase import trusted
from gradient_features import ARMS, physical_inputs
from issue_boundary import prepare
from run_gradient_probe import apply, chunks


def load(weight):
    trusted(weight.parent, weight.name)
    weights = torch.load(weight, map_location="cpu", weights_only=True)
    if set(weights) != set(ARMS) or any(v.shape != (2, 75) or not torch.isfinite(v).all()
                                        for v in weights.values()):
        raise ValueError("Unexpected gradient probe coefficients")
    return weights


@torch.inference_mode()
def issue(inputs, auxiliary, weights):
    condition, _, short = prepare(inputs, auxiliary)
    features = [physical_inputs(field, {k: v[idx] for k, v in short.items()})
                for idx, field in chunks(condition)]
    points = [apply(p, weights)[0] for p in features]
    return {arm: torch.cat([p[arm] for p in points]) for arm in points[0]}


def run():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("auxiliary", type=Path)
    cli.add_argument("weight", type=Path)
    cli.add_argument("packet", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    setup()
    torch.set_num_threads(4)
    q = torch.load(args.packet, map_location="cpu", weights_only=True)
    torch.save(issue(q, args.auxiliary, load(args.weight)), args.output)


if __name__ == "__main__":
    run()
