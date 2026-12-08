"""Issue twenty corrected frames from one observed window and one Native sample."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from audit_coverage import write
from block_data import endpoints
from causal_transport import ARMS, OUT, CausalHead
from episode_data import Support
from fit_block_state import SEEDS
from fit_dynamic import setup
from fit_phase import trusted
from fit_relative_probe import OUT as RELATIVE
from fit_shear_transfer import OUT as SCHEDULE
from fit_transport_state import transport
from kinematics_data import digest
from prepare_initial_field import ARM, FIRST, OUT as INITIAL, model_from
from prepare_members import OUT as TRAIN_CACHE, hash_array, issue
from probe_observability import features, score
from revision_data import ReferenceIssue


@torch.inference_mode()
def from_fields(rows, fields, seed, arm):
    fixed = SCHEDULE / "42"
    alpha = trusted(RELATIVE, "signed.pt")["source_constant"]
    anchor = json.loads((fixed / "definition.json").read_text())["anchor"]
    ends = endpoints(rows, fields, anchor, fixed)
    inputs, scale, refs = features(rows, fields, ends, alpha, anchor)
    first_checkpoint = FIRST / "42" / ARM
    first = model_from(first_checkpoint, inputs[ARM].shape[1])
    estimate = score(first, inputs[ARM], scale)
    trusted(INITIAL, "scalar_profile.csv")
    curve = pd.read_csv(INITIAL / "scalar_profile.csv").coefficient.to_numpy()
    p = transport(rows, fields, ends, estimate, alpha, anchor, curve)

    checkpoint = OUT / str(seed) / arm
    trusted(checkpoint, "step480.pt")
    model = CausalHead(p.features.phase.shared.shape[1]).cuda().eval()
    model.load_state_dict(torch.load(checkpoint / "step480.pt", map_location="cpu", weights_only=True))
    idx = torch.arange(len(p.anchor), device=p.anchor.device)
    point = torch.cat([model(p, part, arm)[0].cpu() for part in idx.split(12)])
    baseline = p.anchor.cpu()
    assert point.shape == fields["x"].shape and point.isfinite().all()
    assert torch.equal(point[:, :, 0], baseline[:, :, 0])
    torch.testing.assert_close(point[:, :, 0], refs["frozen_selector"] + estimate * float(curve[0]))
    return dict(prediction=point, native=fields["native"], early_axis_scalar=baseline,
                first_error_estimate=estimate, first_weights_sha256=digest(first_checkpoint / "step480.pt"),
                continuation_weights_sha256=digest(checkpoint / "step480.pt"))


@torch.inference_mode()
def infer(x, rate, seed, arm):
    if x.ndim != 5 or tuple(x.shape[1:]) != (2, 20, 32, 64) or len(x) == 0 or not x.isfinite().all():
        raise ValueError("Expected finite nonempty physical velocity [N,2,20,32,64].")
    observed = x.float().contiguous()
    r = pd.DataFrame({"rate": np.full(len(observed), rate)})
    net, short = ReferenceIssue(), Support()
    torch.cuda.synchronize()
    start = perf_counter()
    fields, calls = issue(observed, net, short)
    torch.cuda.synchronize()
    issued = perf_counter()
    fields["x"] = observed
    result = from_fields(r, fields, seed, arm)
    torch.cuda.synchronize()
    assert calls == 4 * len(observed)
    return dict(**result, native_denoises=calls, seconds_issue=issued-start,
                seconds_heads=perf_counter()-issued, seed=seed, arm=arm, rate=rate)


def smoke(path, seed, arm):
    if path.exists():
        raise FileExistsError(path)
    meta = trusted(TRAIN_CACHE, "velocity_bank.pt")
    book = torch.load(TRAIN_CACHE / "velocity_bank.pt", map_location="cpu", weights_only=True)
    fields = {key: value[:1] for key, value in book.items() if key != "y"}
    live = infer(fields["x"], 1, seed, arm)
    archived = from_fields(pd.DataFrame({"rate": [1]}), fields, seed, arm)
    rms = (live["prediction"]-archived["prediction"]).square().mean().sqrt().item()
    assert rms < 8e-5, rms
    record = {k: v for k, v in live.items() if not torch.is_tensor(v)}
    record.update(input_sha256=hash_array(fields["x"][0].contiguous()),
                  prediction_sha256=hash_array(live["prediction"][0].contiguous()),
                  cache=meta["products"]["velocity_bank.pt"], cache_replay_rms=rms,
                  first_matches_learned_base=True, inference_uses_true_future=False,
                  code=digest(Path(__file__)), new_confirmation_opened=0)
    write(path, record)
    print(record)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("observations", type=Path, nargs="?")
    cli.add_argument("output", type=Path, nargs="?")
    cli.add_argument("--rate", type=int, choices=(1, 2), default=1)
    cli.add_argument("--seed", type=int, choices=SEEDS, default=42)
    cli.add_argument("--arm", choices=ARMS, default="causal_direct")
    cli.add_argument("--smoke", type=Path)
    args = cli.parse_args()
    setup()
    if args.smoke is not None:
        smoke(args.smoke, args.seed, args.arm)
    else:
        if args.observations is None or args.output is None:
            cli.error("Provide an observation tensor and a new output path, or use --smoke.")
        if args.output.exists():
            raise FileExistsError(args.output)
        x = torch.load(args.observations, map_location="cpu", weights_only=True)
        result = infer(x, args.rate, args.seed, args.arm)
        with args.output.open("xb") as f:
            torch.save(result, f)
