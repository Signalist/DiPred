"""Prepare full-field autonomous histories for supervised parent-error estimation."""
import argparse
import json
from pathlib import Path

import torch

from flow import CHECKPOINT, Native, sha
from .data import CACHE, ROOT, Episodes, groups
from .full_residual import draw
from .full_residual_train import atomic_save
from .residual_change_data import segments
from .simple_res_correspondence_score import load
from .simple_res_dynamics import SCALE

TAG = "parent_error_trajectory"


def paths(seed, role):
    name = f"{TAG}_{seed}_{role}"
    return CACHE / f"{name}.pt", ROOT / "results" / f"{name}_inputs.json"


@torch.inference_mode()
def collect(native, episodes, seed, role):
    model, parent = load("long_pool_fixed", seed, native)
    cases = episodes.cases(200, role, seed)
    data_path, manifest_path = paths(seed, role)
    outputs = ("raw", "correction", "error")
    cfg = dict(source=sha(Path(__file__)), backbone=sha(CHECKPOINT), seed=seed, role=role,
               reach_model_sha256=parent, horizon=200, scale=SCALE, trajectory_steps=[99, 66, 33, 0],
               rows=[[r["file"], r["start"], r["re"]] for r in cases],
               values=dict(raw="normalized native velocity", correction="released minus native / scale",
                           error="measured future minus released / scale"),
               storage="float16 raw and correction, float32 error and window MSE")
    if data_path.exists() and manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        assert previous["config"] == cfg and previous["sha256"] == sha(data_path)
        return

    groups_by_field = {key: [] for key in (*outputs, "mse")}
    trace = []

    def measure(_, args):
        if not trace:
            assert args[0].count_nonzero() == 0
        trace.append(int(args[1][0]))

    hook = native.net.net.register_forward_pre_hook(measure)
    try:
        for rows in groups(cases, 4):
            truth = episodes.load(rows, 200)
            history = truth[:, :, :20].contiguous()
            trajectory = {key: [] for key in groups_by_field}
            for first in range(20, 220, 20):
                trace.clear()
                p = draw(native, history)
                assert trace == cfg["trajectory_steps"]
                x, raw = [(v-native.mean)/native.std for v in (history, p)]
                correction = model(x, raw)
                history = (p+SCALE*correction).contiguous()
                change = truth[:, :, first:first+20]-history
                trajectory["raw"].append(raw.half().cpu())
                trajectory["correction"].append(correction.half().cpu())
                trajectory["error"].append((change/SCALE).cpu())
                trajectory["mse"].append(change.square().mean((1, 2, 3, 4)).cpu())
            for key, blocks in trajectory.items():
                groups_by_field[key].append(torch.stack(blocks, 1))
    finally:
        hook.remove()
    data = {key: torch.cat(values) for key, values in groups_by_field.items()}
    assert all(values.isfinite().all() for values in data.values())
    assert all(data[key].shape == (len(cases), 10, 2, 20, 32, 64) for key in outputs)
    assert all(not parameter.requires_grad for parameter in native.net.parameters())
    # Match the scored residuals on exactly the same histories after coarsening.
    from .residual_change import dataset
    old = dataset(seed, role)
    assert cfg["rows"] == [list(row) for row in old["config"]["episodes"]]
    torch.testing.assert_close(data["mse"], old["mse"].cpu()*SCALE**2, rtol=2.e-5, atol=2.e-9)
    coarse = segments(data["error"].flatten(0, 1)).unflatten(0, (len(cases), 10))
    reference = old["e"].cpu()
    torch.testing.assert_close(coarse, reference, rtol=2.e-5, atol=2.e-5)
    replay_max_difference = float((coarse-reference).abs().max())
    atomic_save(dict(config=cfg, **data), data_path)
    manifest = dict(config=cfg, sha256=sha(data_path), denoiser_sample_calls=len(cases)*10*4,
                    five_frame_error_max_difference=replay_max_difference)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(seed, role, len(cases), manifest["sha256"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 7])
    parser.add_argument("--roles", nargs="+", choices=("fit", "dev"), default=["fit", "dev"])
    args = parser.parse_args()
    native = Native()
    for role in args.roles:
        episodes = Episodes("dipred", role)
        for seed in args.seeds:
            collect(native, episodes, seed, role)
