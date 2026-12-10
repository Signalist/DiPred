"""Compare reissued forecasts on identical real target times."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from audit_pairs import SHIFTS, content, measured, numerical
from cadence_data import Context, Issue, UNIT, acquire, unpack
from history_basis import XOnlyCenter, native_defaults
from kinematics_data import device, digest, physical


HERE = Path(__file__).resolve().parent


def issue(fields, native, context, history):
    q, trace, _, calls = acquire(native.native, fields)
    assert calls == len(fields)*4
    stats = native.norm
    d = q + UNIT*unpack(native.direct((trace-stats["mean"])/stats["scale"])[0])
    _, refs = context(fields, q, d, benchmarks=True)
    h, *_ = history(fields)
    return dict(native=q, ordinary=refs["ordinary_logit"], history=physical(h),
                persistence=fields[:, :, -1:].expand_as(q)), calls


def evaluate(info, anchor, truth, before, after, shift):
    error = truth - before
    d = after - before
    energy = d.square().mean((0, 2, 3))
    dot = (d*error).mean((0, 2, 3))
    aligned = (truth-after).square().mean((0, 2, 3))
    fixed = error.square().mean((0, 2, 3))
    assert torch.allclose(fixed - aligned, 2*dot - energy, atol=2e-8, rtol=2e-5)
    numbers = torch.stack((fixed, aligned, energy, dot), -1).tolist()
    return [dict(info, predictor=anchor, shift=shift, older_lead=shift+lead, newer_lead=lead,
                 old_mse=p, new_mse=q, update_energy=e, update_alignment=c)
            for lead, (p, q, e, c) in enumerate(numbers, 1)]


@torch.inference_mode()
def main():
    device()
    native_defaults()
    inventory = pd.read_csv(HERE / "pair_inventory.csv")
    assets = json.loads((HERE / "pair_inventory.json").read_text())
    assert digest(HERE / "pair_inventory.csv") == assets["inventory_sha"]
    native, context, history = Issue("strong"), Context(), XOnlyCenter()
    records = []
    calls = 0
    for role, load in (("fit", measured), ("source_selection", measured),
                       ("sim_fit", numerical), ("sim_validation", numerical)):
        for info, windows in load(role):
            expected = inventory[inventory.role.eq(role) & inventory.file.eq(info["file"])]
            assert expected.x_sha.tolist() == [content(x[:, :20]) for x in windows]
            assert expected.y_sha.tolist() == [content(x[:, 20:]) for x in windows]
            forecasts, count = issue(windows[:, :, :20].cuda().contiguous(), native, context, history)
            calls += count
            y = windows[:, :, 20:].cuda()
            for j, shift in enumerate(SHIFTS[1:], 1):
                verify = y[0, :, shift:]
                end = 20-shift
                assert torch.equal(verify, y[j, :, :end])
                for key, f in forecasts.items():
                    records.extend(evaluate(info, key, verify, f[0, :, shift:], f[j, :, :end], shift))
                earlier = forecasts["ordinary"][0, :, shift:] - forecasts["history"][0, :, shift:]
                fresh_h = forecasts["history"][j, :, :end]
                carried = fresh_h + earlier
                current = forecasts["ordinary"][j, :, :end]
                records.extend(evaluate(info, "ordinary_increment_refresh", verify, carried, current, shift))
                misaligned = carried + (current-carried).roll((8, 16), dims=(-2, -1))
                records.extend(evaluate(info, "ordinary_increment_translation", verify, carried, misaligned, shift))
    output = pd.DataFrame(records)
    assert len(output) == 1344 and calls == 96
    output.to_csv(HERE / "same_time_leads.csv", index=False)
    columns = ["old_mse", "new_mse", "update_energy", "update_alignment"]
    unit = output.groupby(["role","domain","file","predictor","shift"])[columns].mean().reset_index()
    unit["gain"] = 100*(1-unit.new_mse/unit.old_mse)
    unit.to_csv(HERE / "same_time_files.csv", index=False)
    table = unit.groupby(["role","domain","predictor","shift"])[columns].mean()
    table["gain"] = 100*(1-table.new_mse/table.old_mse)
    table.to_csv(HERE / "same_time_summary.csv")
    (HERE / "same_time_receipt.json").write_text(json.dumps(dict(
        code=digest(Path(__file__)), input_inventory=assets["inventory_sha"], native_calls=calls,
        native_calls_per_window=4, physical_rows=len(output), original_files=8,
        independent_confirmation_opened=0, explicit_offline_component_intervention=True,
    ),indent=2)+"\n")
    print("Compared", len(output), "actual same-target forecasts with", calls, "denoises in 24 independent executions.")


if __name__ == "__main__":
    main()
