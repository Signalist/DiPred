"""Issue the coverage-trained continuation with one frozen Native forecast."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from audit_coverage import write
from episode_data import Support
from fit_dynamic import setup
from fit_phase import trusted
from infer_staged_phase import pack
from kinematics_data import digest
from prepare_members import OUT as CACHE, hash_array, issue
from revision_data import ReferenceIssue

from fit_coverage import DIRECT, OUT as FIT, SEED, load_head
from repeat_coverage import OUT as REPLICATED

SEEDS = (SEED, 7, 109)


@torch.inference_mode()
def read(packet, seed):
    root = FIT if seed == SEED else REPLICATED / str(seed)
    head_folder = root / "new_domain"
    base = packet.anchor.cpu()
    net = load_head(packet, head_folder, 480)
    after_load = perf_counter()
    ids = torch.arange(len(base), device=packet.anchor.device)
    forecast = torch.cat([net(packet, idx, DIRECT)[0].cpu() for idx in ids.split(12)])
    torch.cuda.synchronize()
    assert forecast.shape == base.shape and torch.equal(forecast[:, :, 0], base[:, :, 0])
    assert forecast.isfinite().all()
    return dict(forecast=forecast, weights=digest(head_folder / "step480.pt"),
                first_scalar=base, seconds_head=perf_counter()-after_load,
                continuation_parameters=sum(p.numel() for p in net.parameters()))


@torch.inference_mode()
def infer(x, rate, seed):
    if x.ndim != 5 or tuple(x.shape[1:]) != (2, 20, 32, 64) or not len(x) or not x.isfinite().all():
        raise ValueError("Expected finite observed velocity [N,2,20,32,64].")
    if rate not in (1, 2) or seed not in SEEDS:
        raise ValueError("Choose a registered cadence and fitted seed.")
    observed = x.float().contiguous().cpu()
    rows = pd.DataFrame({"rate": np.full(len(x), rate)})
    reference, aux = ReferenceIssue(), Support()
    torch.cuda.synchronize()
    started = perf_counter()
    fields, native_calls = issue(observed, reference, aux)
    torch.cuda.synchronize()
    issued = perf_counter()
    assert native_calls == 4 * len(x)
    fields["x"] = observed
    p = pack(rows, fields)
    torch.cuda.synchronize()
    packed = perf_counter()
    predicted = read(p, seed)
    return dict(**predicted, native=fields["native"], native_denoises=native_calls,
                seconds_issue=issued-started, seconds_pack=packed-issued, rate=rate, seed=seed)


def smoke(destination, seed):
    if destination.exists():
        raise FileExistsError(destination)
    previous = trusted(CACHE, "velocity_bank.pt")
    stored = torch.load(CACHE / "velocity_bank.pt", map_location="cpu", weights_only=True)
    inputs = {name: value[:1] for name, value in stored.items() if name != "y"}
    del stored
    raw = infer(inputs["x"], rate=1, seed=seed)
    cached = read(pack(pd.DataFrame({"rate": [1]}), inputs), seed)
    rms = (raw["forecast"] - cached["forecast"]).square().mean().sqrt().item()
    assert rms < 8e-5
    summary = {k: v for k, v in raw.items() if not torch.is_tensor(v)}
    write(destination, dict(**summary, live_cache_rms=rms, input_sha256=hash_array(inputs["x"][0].contiguous()),
                            cache_sha256=previous["products"]["velocity_bank.pt"], code=digest(Path(__file__)),
                            true_future_used=False, opened_new_confirmation=0))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("observed", type=Path, nargs="?")
    cli.add_argument("output", type=Path, nargs="?")
    cli.add_argument("--rate", type=int, choices=(1, 2), default=1)
    cli.add_argument("--seed", type=int, choices=SEEDS, default=SEED)
    cli.add_argument("--smoke", type=Path)
    args = cli.parse_args()
    setup()
    if args.smoke:
        smoke(args.smoke, args.seed)
        return
    if args.observed is None or args.output is None:
        cli.error("Supply observed and output paths, or use --smoke.")
    observed = torch.load(args.observed, map_location="cpu", weights_only=True)
    issued = infer(observed, args.rate, args.seed)
    with args.output.open("xb") as f:
        torch.save(issued, f)


if __name__ == "__main__":
    main()
