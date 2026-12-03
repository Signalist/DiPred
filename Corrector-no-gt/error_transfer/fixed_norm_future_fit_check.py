"""Test source fitting with an isolated parent direction and a single measured child."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import pandas as pd
import torch

from flow import CHECKPOINT, Native, sha
from .data import Episodes, ROOT
from .fixed_norm_future_residual import R, TAG, SPATIAL, direction, model_for
from .full_residual_train import atomic_save
from .local_pulse_credit import Trajectory

STEPS = 96
T = 80
EVAL_EVERY = 24
COUNT = 4


@dataclass
class Pair:
    prefix_context: tuple
    parent_input: torch.Tensor
    parent_anchor: torch.Tensor
    parent_truth: torch.Tensor
    child_truth: torch.Tensor


def episodes(source, seed):
    origins = {}
    for row in source.cases(120, "fit", seed+9829):
        origins.setdefault(row["file"], []).append(row)
    by_re = {}
    for rows in origins.values():
        by_re.setdefault(rows[0]["re"], []).append(rows)
    regimes = sorted(by_re)
    indices = [round(j*(len(regimes)-1)/(COUNT-1)) for j in range(COUNT)]
    spectra = [by_re[regimes[i]][0] for i in indices]
    return [x[0] for x in spectra], [x[-1] for x in spectra]


@torch.no_grad()
def prepare(trace, learner, source, rows):
    seq = source.load(rows, T+40)
    prefix = seq[:, :, :20].contiguous()
    ctx = learner.prepare(prefix)
    h = prefix
    for t in range(0, T, 20):
        h, _ = trace.issue(learner, ctx, h, t)
    inputs = []
    handle = learner.read.register_forward_pre_hook(lambda _, args: inputs.append(args[0]))
    trace.stages.clear()
    try:
        raw, a, b, _ = learner.components(trace.native, ctx, h, T)
    finally:
        handle.remove()
    assert len(inputs) == 1 and trace.stages == [99, 66, 33, 0]
    return Pair(ctx, inputs[0], (raw+a+b).contiguous(), seq[:, :, T+20:T+40], seq[:, :, T+40:T+60])


def release_parent(head, pair):
    norm = pair.prefix_context[0][1]
    coarse = head(pair.parent_input)
    dense = coarse.repeat_interleave(SPATIAL, 3).repeat_interleave(SPATIAL, 4)
    return (pair.parent_anchor+direction(dense, norm)).contiguous()


def child_loss(trace, head, child, pair):
    issued = release_parent(head, pair)
    released, _ = trace.issue(child, pair.prefix_context, issued, T+20)
    future = released-pair.child_truth
    unit = pair.prefix_context[0][1]
    return (future/unit).square().mean(), future.square().mean((1, 2, 3, 4)), (issued-pair.parent_truth).square().mean((1, 2, 3, 4))


def fit_check(native, source, seed):
    learner, initial = model_for(native, seed, "ordered", last=True)
    child, _ = model_for(native, seed, "ordered", last=True)
    child.requires_grad_(False)
    optimize = learner.read.train()
    optimizer = torch.optim.AdamW(optimize.parameters(), lr=.002, weight_decay=1.e-5)
    base_rows, later_rows = episodes(source, seed)
    assert all(a["file"]==b["file"] and a["start"]!=b["start"] for a,b in zip(base_rows,later_rows))
    columns = []
    with Trajectory(native) as trace:
        pairs = [(role, prepare(trace, learner, source, rows), rows)
                 for role, rows in (("fit", base_rows), ("other_origin", later_rows))]
        initial_calls = trace.calls
        assert initial_calls == 2*COUNT*4*(T//20+1)

        @torch.no_grad()
        def evaluate(step):
            for role, pair, rows in pairs:
                _, future, current = child_loss(trace, optimize, child, pair)
                for item, f, c in zip(rows, future.tolist(), current.tolist()):
                    columns.append(dict(seed=seed, role=role, step=step, file=item["file"], condition=item["re"],
                                        origin=item["start"], current_mse=c, next_mse=f))

        evaluate(0)
        for j in range(1, STEPS+1):
            optimizer.zero_grad(set_to_none=True)
            loss, _, _ = child_loss(trace, optimize, child, pairs[0][1])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(optimize.parameters(), 2., error_if_nonfinite=True)
            optimizer.step()
            if j % EVAL_EVERY == 0:
                evaluate(j)
        expected = initial_calls + COUNT*4*(STEPS + 2*(1+STEPS//EVAL_EVERY))
        assert trace.calls == expected

    manifest = dict(seed=seed, count=COUNT, t=T, steps=STEPS, eval_every=EVAL_EVERY,
                    trained_parent=initial["sha256"], backbone=sha(CHECKPOINT), training_input_calls=initial_calls,
                    code=sha(Path(__file__)), sample_denoiser_calls=expected, purpose="source_fit_diagnostic")
    stem = f"{TAG}_{seed}_isolated_fit"
    atomic_save(dict(config=manifest, head=optimize.state_dict(), optimizer=optimizer.state_dict(),
                     rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all()),
                ROOT/"weights"/f"{stem}_resume.pt")
    (R/f"{stem}_budget.json").write_text(json.dumps(manifest, indent=2)+"\n")
    frame = pd.DataFrame(columns)
    frame.to_csv(R/f"{stem}_metrics.csv", index=False)
    agg = frame.groupby(["role", "step"])[["current_mse","next_mse"]].mean()
    print(agg.to_string(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    fit_check(Native(), Episodes("dipred", "fit"), args.seed)
