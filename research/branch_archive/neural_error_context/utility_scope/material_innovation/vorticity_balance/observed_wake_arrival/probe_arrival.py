"""Test whether a delayed observation upstream predicts a signed downstream correction."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acquire import CACHE, save
from acquire_poitiers import sha_file, write
from expanded_velocity_replay import ANCHOR_LABEL, CASE_KEYS, HISTORY, read_issued
from fit_horizon_state import save_receipt, verify
from measured_replay import EXPANDED, cache
from run_innovations import read_json
from score_coverage import compare
from score_external import GZIP
from score_grouped import grouped_bounds

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "probe"
ARMS = ("upstream", "downstream", "local_delay", "reversed_donor")
SITES = slice(24, 40)
LEADS = 5
TINY = 1e-16


def patch(x, time, offset=0):
    return x[:, time, :, slice(SITES.start-offset, SITES.stop-offset)]


def amplitude(donor, target):
    return (donor.mul(target).sum() / donor.square().sum().clamp_min(TINY)).clamp(0, 2)


def donors(x, along):
    train = range(12, 16)
    dates = range(16, 20)
    future = range(20, 20+LEADS)
    anomaly = x - x[:, :16].mean(dim=1, keepdim=True)
    target = patch(anomaly, train)
    candidates = []
    for distance in (8, 16, 24):
        for lag in range(5, 13):
            sample = patch(anomaly, [i-lag for i in train], along*distance)
            corr = sample.mul(target).sum() / (sample.norm()*target.norm()).clamp_min(TINY)
            candidates.append((corr.item(), distance, lag))
    corr, distance, lag = max(candidates)
    assert min(train)-lag >= 0 and max(future)-lag < x.shape[1]
    offsets = dict(upstream=along*distance, downstream=-along*distance, local_delay=0,
                   reversed_donor=along*distance)
    held = patch(anomaly, dates)
    fields, hindcast = {}, []
    for arm in ARMS:
        def take(indices):
            mapped = [i-lag for i in indices]
            if arm == "reversed_donor":
                mapped.reverse()
            return patch(anomaly, mapped, offsets[arm])

        gain = amplitude(take(train), target)
        fields[arm] = gain * take(future) + patch(x[:, :16].mean(dim=1, keepdim=True), slice(None))
        error = (gain*take(dates) - held).square().mean().item()
        hindcast.append(dict(arm=arm, distance=distance, lag=lag, select_corr=corr, gain=gain.item(),
                             mse=error, persistence_mse=(held - patch(anomaly, slice(15, 16))).square().mean().item()))
    return fields, hindcast


def anomaly(x):
    return x - x.mean(dim=1, keepdim=True)


def increments(p, b, h, fields):
    focus = tuple(patch(x, slice(LEADS)) for x in (p, b, h))
    center, native, history = focus
    span = torch.stack([anomaly(v-center).flatten() for v in (native, history)], dim=1)
    basis, values, _ = torch.linalg.svd(span, full_matrices=False)
    basis = basis[:, values > values.max()*1e-8]
    length = 0.1 * center.diff(dim=1).square().mean().sqrt() * np.sqrt(center.numel())
    actions = {}
    for arm, proposal in fields.items():
        d = anomaly(proposal-center).flatten()
        d = d - basis @ (basis.mT @ d)
        assert d.norm() > TINY
        field = (d * length / d.norm()).view_as(center)
        assert (basis.mT @ field.flatten()).abs().max() < 1e-9
        assert field.mean(dim=1).abs().max() < 1e-9
        z = torch.zeros_like(p)
        z[:, :LEADS, :, SITES] = field
        actions[arm] = z
    return actions


@torch.inference_mode()
def issue():
    if (OUT / "issued.json").is_file():
        return
    issued, binding, _ = read_issued()
    old, stamp = cache(EXPANDED, "observed.json")
    assert stamp == binding["data"]["expanded_observed"]
    meta = pd.DataFrame(issued["rows"])[CASE_KEYS]
    assert meta.equals(pd.DataFrame(old["rows"])[CASE_KEYS])
    reg = read_json(EXPANDED / "registration.json")
    coord = {r["file"]: r["coordinate_audit"]["raw_dx"] for r in reg["source"]}
    points = issued["predictions"]
    p, b, h = (points[k].double() for k in (ANCHOR_LABEL, "native", HISTORY))
    results, rows = [], []
    for index, row in enumerate(meta.to_dict("records")):
        past = old["x"][index].double()
        bulk = past[0, :16].mean().item()
        assert coord[row["file"]] != 0 and bulk != 0
        along = 1 if coord[row["file"]] * bulk > 0 else -1
        trial, logs = donors(past, along)
        results.append(increments(p[index], b[index], h[index], trial))
        rows.extend(dict(row, **rec, streamwise_sign=along, physics_dx_m=coord[row["file"]],
                         bulk_velocity_m_s=bulk) for rec in logs)
    OUT.mkdir(exist_ok=True)
    scores = OUT / "observed_hindcast.csv"
    pd.DataFrame(rows).to_csv(scores, index=False)
    lock = dict(code=sha_file(__file__), protocol=sha_file(ROOT / "PROTOCOL.md"), observations=stamp,
                registration=sha_file(EXPANDED / "registration.json"), parent_data=binding["data"],
                parent_forecast=sha_file(ROOT.parent / "actuation_state/expanded_velocity/issue.json"),
                hindcast=sha_file(scores), new_native_denoises=0, targets_read=0)
    data = CACHE / f"wake-arrival-{lock['code'][:16]}-{lock['parent_forecast'][:16]}.pt"
    save(dict(point=p, actions={a: torch.stack([row[a] for row in results]) for a in ARMS}), data)
    write(OUT / "issued.json", dict(lock, archive=data.name, tensor=sha_file(data)))


def paired(frame, metric):
    files = frame.assign(label=frame.arm, domain="measured_cylinder", clock=frame.rate).groupby(
        ["domain", "group", "file", "clock", "label"], as_index=False)[metric].mean()
    out = []
    for arm, ref in (("upstream", a) for a in frame.arm.unique() if a != "upstream"):
        bounds, count = grouped_bounds(files, metric, arm, ref)
        out.extend(dict(arm=arm, reference=ref, metric=metric, groups=count,
                        group_lo=bounds[0, r["rate"]], group_hi=bounds[1, r["rate"]], **r)
                   for r in compare(files, metric, arm, ref) if r["domain"] != "macro")
    return out


@torch.inference_mode()
def score():
    r = read_json(OUT / "issued.json")
    data = CACHE / r["archive"]
    assert r["code"] == sha_file(__file__) and r["tensor"] == sha_file(data) and r["targets_read"] == 0
    issued = torch.load(data, weights_only=True, map_location="cpu")
    receipt = read_json(EXPANDED / "target.json")
    assert receipt["issue"] == r["parent_data"]["expanded_forecast"] and receipt["cross_original_exact_overlap"] == 0
    pack, stamp = cache(EXPANDED, "target.json")
    e = pack["y"].double() - issued["point"]
    past = pd.read_csv(OUT / "observed_hindcast.csv")
    assert r["hindcast"] == sha_file(OUT / "observed_hindcast.csv")
    rows = past[past.arm.eq("upstream")][CASE_KEYS].reset_index(drop=True)
    outcomes = []
    for arm, delta in (("frozen_mixture", torch.zeros_like(e)), *issued["actions"].items()):
        dot = (e*delta).mean((1, 2, 3, 4))
        power = delta.square().mean((1, 2, 3, 4))
        gain = (dot / power.clamp_min(TINY)).clamp(0, 4)
        squared = (e-delta).square()
        for lead in range(20):
            outcomes.append(rows.assign(arm=arm, lead=lead+1, mse=squared[:, :, lead].mean((1, 2, 3)).numpy(),
                band_mse=squared[:, :, lead, :, SITES].mean((1, 2, 3)).numpy(),
                twice_alignment=(2*e[:, :, lead]*delta[:, :, lead]).mean((1, 2, 3)).numpy(),
                action_energy=delta[:, :, lead].square().mean((1, 2, 3)).numpy(),
                oracle_mse=(e[:, :, lead]-gain[:, None, None, None]*delta[:, :, lead]).square().mean((1, 2, 3)).numpy()))
        relation = e.square().mean((1, 2, 3, 4)) - 2*dot + power
        torch.testing.assert_close(relation, squared.mean((1, 2, 3, 4)), rtol=1e-12, atol=1e-14)
    forecasts = pd.concat(outcomes, ignore_index=True)
    forecasts.to_csv(OUT / "forecast_leads.csv.gz", index=False, compression=GZIP)
    all_pairs = []
    for name, frame, metric in (("observed_tail", past, "mse"), ("whole_window", forecasts, "mse"),
                                 ("active_band", forecasts.query("lead <= 5"), "band_mse"),
                                 ("bounded_oracle", forecasts, "oracle_mse")):
        all_pairs.extend(dict(row, view=name) for row in paired(frame, metric))
    summary = pd.DataFrame(all_pairs)
    summary.to_csv(OUT / "paired.csv", index=False)
    save_receipt(OUT, "receipt.json", issue=sha_file(OUT / "issued.json"), target=stamp,
                 new_native_denoises=0, originals=rows.file.nunique(), windows=len(rows),
                 independent_confirmation_opened=0, learned_updates=0)
    verify(OUT)
    print(summary.query("rate == 0")[["view", "reference", "effect_pct", "group_lo", "group_hi"]]
          .round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("issue", "score"))
    torch.set_num_threads(4)
    (issue if cli.parse_args().stage == "issue" else score)()
