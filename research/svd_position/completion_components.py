"""Remeasure per-channel MSE in controlled repetitions of formal training."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from research.structured_residual.train import batches
from . import train
from .completion_data import PLAN, formal_id, table, write_table
from .model import PositionCorrector


def component_mse(delta, group, ids, scale):
    residual = group["truth"][ids] - group["base"][ids]
    physical = (residual - delta.detach()).square().mean((0, 2, 3, 4))
    normalized = ((residual - delta.detach()) / scale).square().mean((0, 2, 3, 4))
    return torch.stack((normalized, physical))


def replay(cache, original, new, root):
    train.configure()
    seed = PLAN["seed"]
    steps = PLAN["formal_updates"]
    fit, val, setup, hashes = train.artifacts(cache, "cuda")
    protocol = json.loads((new / "protocol_receipt.json").read_text())
    assert {k: protocol[k] for k in hashes} == hashes
    warm = original / "warm" / f"{seed}.pt"
    assert train.digest(warm) == protocol["warm_sha256"]
    names = [PLAN["matched_control"], *(formal_id(spec["objective"], r)
                                       for spec in PLAN["positions"].values() for r in spec["rho"])]
    torch.manual_seed(seed)
    model = PositionCorrector(*setup).cuda()
    targets = train.target_cache(model, fit)
    all_rows, receipts = [], {}
    columns = ("training_mse", "validation_mse_pre_update", "total_loss", "mse_grad_norm",
               "svd_loss", "svd_grad_norm", "clip_before")
    for name in names:
        store = original if (original / "receipts" / f"{name}.json").exists() else new
        assert train.known(store, name), name
        reference = json.loads((store / "receipts" / f"{name}.json").read_text())
        track = table(store / "traces" / f"{name}.csv.gz")
        assert len(track) == steps
        assert reference["warm_sha256"] == protocol["warm_sha256"]
        state = torch.load(warm, map_location="cuda")
        model.load_state_dict(state["model"])
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                      lr=train.P["lr"], weight_decay=train.P["weight_decay"])
        optimizer.load_state_dict(state["optimizer"])
        ids = iter(batches(seed+1103,len(fit["history"]),steps))
        fit_rows, val_rows = [], []
        val_ids = slice(None)

        def track_forward(_model, args, output):
            if isinstance(output, tuple):
                fit_ids = next(ids).to(model.scale.device)
                fit_rows.append(component_mse(output[0], fit, fit_ids, model.scale))
            elif len(val_rows) < steps:
                val_rows.append(component_mse(output, val, val_ids, model.scale))

        handle = model.register_forward_hook(track_forward)
        try:
            trace, validation, _ = train.optimize(model, optimizer, fit, val, targets, seed,
                                                   reference["arm"], reference["lambda"],
                                                   reference["rho"], steps, reference["mode"], None)
        finally:
            handle.remove()
        assert len(fit_rows) == len(val_rows) == len(trace) == steps, name
        checked = [k for k in columns if track[0].get(k)]
        actual = np.array([[r[k] for k in checked] for r in trace])
        expected = np.array([[float(r[k]) for k in checked] for r in track])
        trace_matches = bool(np.allclose(actual, expected, rtol=3e-5, atol=1e-9))
        checkpoint = torch.load(store/"weights"/f"{name}.pt", map_location="cuda")["model"]
        largest_difference = 0.
        terminal_matches = True
        for key, expected_tensor in checkpoint.items():
            observed_tensor = model.state_dict()[key]
            terminal_matches &= torch.allclose(observed_tensor, expected_tensor, rtol=5e-5, atol=5e-7)
            largest_difference = max(largest_difference, float((observed_tensor - expected_tensor).abs().max()))
        train_mse = torch.stack(fit_rows).cpu().numpy()
        val_mse = torch.stack(val_rows).cpu().numpy()
        np.testing.assert_allclose(train_mse[:,0,:].mean(1), [r["training_mse"] for r in trace],
                                   rtol=4e-6, err_msg=name)
        np.testing.assert_allclose(val_mse[:,0,:].mean(1), [r["validation_mse_pre_update"] for r in trace],
                                   rtol=4e-6, err_msg=name)
        for idx in range(steps):
            for c, component in enumerate("uv"):
                row = trace[idx]
                regularizer = row.get("weighted_svd_loss") or 0.
                all_rows.append(dict(id=name, seed=seed, step=idx+1, global_step=idx+301, channel=component,
                                     train_mse=float(train_mse[idx,0,c]),
                                     train_physical_mse=float(train_mse[idx,1,c]),
                                     validation_mse=float(val_mse[idx,0,c]),
                                     validation_physical_mse=float(val_mse[idx,1,c]),
                                     train_mse_joint=row["training_mse"],
                                     validation_mse_joint=row["validation_mse_pre_update"],
                                     raw_svd_loss_joint=row.get("svd_loss"),
                                     weighted_svd_loss_joint=row.get("weighted_svd_loss"),
                                     total_loss_joint=row["total_loss"],
                                     component_mse_plus_joint_regularizer=float(train_mse[idx,0,c])+regularizer))
        receipts[name] = dict(source_trace_sha256=reference["trace_sha256"], steps=steps,
                              trace_matches_reference=trace_matches, terminal_matches_reference=terminal_matches,
                              max_terminal_tensor_abs_difference=largest_difference, compared_columns=checked,
                              max_compared_trace_abs_difference=float(np.max(np.abs(actual-expected))),
                              validation_post_update=validation)
        print("measured per-channel repeat", name, "matches reference:", trace_matches, terminal_matches, flush=True)
    write_table(root/"training/formal_component_mse.csv.gz", all_rows)
    train.publish_json(root/"training/formal_component_receipt.json",
                       dict(replay_source_sha256=train.digest(Path(__file__)), runs=receipts,
                            warm_sha256=protocol["warm_sha256"],
                            terminal_tensor_rtol=5e-5, terminal_tensor_atol=5e-7,
                            step_log_rtol=3e-5, step_log_atol=1e-9))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "original", "new", "root"):
        parser.add_argument(key, type=Path)
    a = parser.parse_args()
    replay(a.cache, a.original, a.new, a.root)


if __name__ == "__main__":
    main()
