"""Measure changes in independent releases when the observed record advances by five frames."""
import hashlib
import json

import numpy as np
import pandas as pd
import torch

from .data import Episodes, ROOT, groups
from .full_residual_matched_age import predict_without_source_donors
from .full_residual_phase_pairs import SHIFT, phase_losses, sample_pairs
from .full_residual_score import build
from wake_audit.evaluate import configure

CONTROL = "32-temporal-direct-42-decoderphaseabsoluteprefix"
CHANGE = "32-temporal-direct-42-decoderphasechangeprefix"


def audit(data):
    rng = np.random.default_rng(97)
    for _ in range(100):
        rows = sample_pairs(data.rows, rng, 4)
        for early, late in zip(rows[::2], rows[1::2]):
            assert early["file"] == late["file"]
            assert late["start"] == early["start"] + SHIFT
            assert late["start"] + 220 <= early["frames"]
    torch.manual_seed(29)
    pred = torch.randn(4, 2, 20, 7, 8, dtype=torch.float64, requires_grad=True)
    target = torch.randn_like(pred)
    weight = torch.rand(4, dtype=pred.dtype)
    common, change = phase_losses(pred, target, weight)
    pair_weight = weight.reshape(-1, 2).mean(1).repeat_interleave(2)
    usual = ((pred-target).square().mean((1, 2, 3, 4))*pair_weight).mean()
    grad, = torch.autograd.grad(change, pred)
    signed = float((grad[::2] + grad[1::2]).abs().max())
    gap = float((usual - common - change).abs().detach())
    assert gap < 1e-12 and signed < 1e-12 and grad.norm() > 0
    out = dict(checked_source_pairs=200, observed_start_shift=SHIFT,
               ordinary_loss_identity_max_abs=gap, opposite_gradient_max_abs=signed,
               change_gradient_norm=float(grad.norm()))
    controls = [torch.load(ROOT/"weights"/f"full_residual_w32_temporal_direct_s42_decoderphase{tag}prefix_resume.pt",
                           map_location="cpu") for tag in ("absolute", "change")]
    configs = [state["config"].copy() for state in controls]
    for cfg in configs:
        cfg.pop("phase_pairs")
        cfg.pop("variant")
    assert configs[0] == configs[1]
    cfg = configs[0]
    rng = np.random.default_rng(cfg["seed"])
    digest = hashlib.sha256()
    for step, (one, two) in enumerate(zip(*(state["progress"] for state in controls)), start=1):
        assert (one["step"], one["start_window"], one["unroll"], one["lr"]) == (
            two["step"], two["start_window"], two["unroll"], two["lr"])
        fraction = step/cfg["steps"]
        recent = 0 if fraction <= .12 else int(rng.integers(0, 5 if fraction <= .32 else 10))
        assert one["start_window"] == min(recent, 10-one["unroll"])
        for row in sample_pairs(data.rows, rng, cfg["batch"]):
            digest.update(f"{step} {row['file']} {row['start']}\n".encode())
    assert step == cfg["steps"] == len(controls[0]["progress"]) == len(controls[1]["progress"])
    assert rng.bit_generator.state == controls[0]["numpy_rng"] == controls[1]["numpy_rng"]
    out.update(replayed_optimizer_steps=step, source_draws=step*cfg["batch"],
               replayed_source_origins_sha256=digest.hexdigest())
    (ROOT/"results/full_residual_phase_pair_audit.json").write_text(json.dumps(out, indent=2)+"\n")


@torch.inference_mode()
def score(ds, role, arms):
    cases = ([dict(row, start=0) for row in ds.rows] if role == "source"
             else ds.cases(200, "dev"))
    cases = [r for r in cases if r["start"] + 220 + SHIFT <= r["frames"]]
    out = []
    for arm in arms:
        check_partner = role == "development" and arm == CHANGE
        model = build(arm)
        for batch in groups(cases, 3):
            pair = [dict(row, start=row["start"] + shift) for row in batch for shift in (0, SHIFT)]
            seq = ds.load(pair, 200)
            prefix = seq[:, :, :20].contiguous()
            last = prefix

            def issued(t, h, *values):
                nonlocal last
                assert torch.equal(h, last)
                last = values[-1]

            if role == "source" and arm == "corrected":
                pred = predict_without_source_donors(model, prefix, 10, pair, issued)
            else:
                pred = model(prefix, 200, observe=issued)
            if check_partner:
                altered = prefix.clone()
                altered[1::2] = altered[1::2].flip(2)
                alternative = model(altered, 200)
                unchanged = float((pred[::2]-alternative[::2]).abs().max())
                changed = float((pred[1::2]-alternative[1::2]).abs().max())
                assert unchanged < 1e-7 and changed > 1e-6
                receipt = dict(unchanged_partner_max_abs=unchanged, changed_prefix_max_abs=changed,
                               physical_forecast_frames=200, independent_pairs=len(batch))
                (ROOT/"results/full_residual_phase_partner_audit.json").write_text(
                    json.dumps(receipt, indent=2)+"\n")
                check_partner = False
            y = seq[:, :, 20:]
            forecast = (pred[1::2]-pred[::2]).unflatten(2, (10, 20))
            measured = (y[1::2]-y[::2]).unflatten(2, (10, 20))
            for component in ("full", "window_mean", "wave"):
                a, b = forecast, measured
                if component == "window_mean":
                    a, b = a.mean(3, keepdim=True), b.mean(3, keepdim=True)
                if component == "wave":
                    a, b = a-a.mean(3, keepdim=True), b-b.mean(3, keepdim=True)
                dims = (1, 3, 4, 5)
                values = torch.stack((b.square().mean(dims), a.square().mean(dims),
                                      (a*b).mean(dims), (a-b).square().mean(dims)), -1).cpu().numpy()
                for row, scores in zip(batch, values):
                    for j, (truth, power, dot, mse) in enumerate(scores):
                        out.append(dict(role=role, file=row["file"], condition=row["re"], origin=row["start"],
                                        later_origin=row["start"]+SHIFT, arm=arm, t=20*j, component=component,
                                        truth=truth, power=power, dot=dot, mse=mse))
        print("phase response completed", role, arm, len(cases), flush=True)
    return pd.DataFrame(out)


def summarize(d):
    metrics = ["truth", "power", "dot", "mse"]
    keys = ["role", "arm", "component"]
    assert not d.duplicated(keys+["file", "origin", "t"]).any()
    assert (d.later_origin-d.origin).eq(SHIFT).all()
    assert np.allclose(d.mse, d.truth + d.power - 2*d["dot"], rtol=5e-6, atol=2e-11)
    tables = []
    for lo, hi in ((1, 20), (21, 40), (41, 60), (21, 200), (161, 200)):
        sub = d[(d.t >= lo-1) & (d.t < hi)]
        files = sub.groupby(keys+["condition", "file"])[metrics].mean()
        per_re = files.groupby(keys+["condition"]).mean()
        equal = per_re.groupby(keys).mean().assign(condition="equal_Re").set_index("condition", append=True)
        tables.append(pd.concat([per_re, equal]).reset_index().assign(lo=lo, hi=hi))
    table = pd.concat(tables, ignore_index=True)
    table["skill_pct"] = 100*(1 - table.mse/table.truth)
    table["correlation"] = table["dot"] / np.sqrt(table.truth*table.power)
    table.to_csv(ROOT/"results/full_residual_phase_response_summary.csv", index=False)
    print(table.query('condition == "equal_Re" and lo == 21 and hi == 200 and component == "full"')[
        ["role", "arm", "skill_pct", "correlation"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    configure("cuda")
    all_rows = []
    for split, role in (("fit", "source"), ("dev", "development")):
        dataset = Episodes("dipred", split)
        if split == "fit":
            audit(dataset)
        all_rows.append(score(dataset, role, ("corrected", CONTROL, CHANGE)))
        del dataset
    frame = pd.concat(all_rows, ignore_index=True)
    frame.to_csv(ROOT/"results/full_residual_phase_response.csv.gz", index=False)
    summarize(frame)
