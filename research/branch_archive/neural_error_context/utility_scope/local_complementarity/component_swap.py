"""Decompose a training-mixture effect using frozen pair and free components."""

import json
from pathlib import Path

import pandas as pd
import torch

from analyze_alignment import paired
from fit_local import SCREEN, data_step, load_model
from history_basis import native_defaults
from kinematics_data import device, digest
from local_data import HERE, load_pool
from physical_metrics import rows as physical_rows
from readout_data import VALID
from score_calibrator import METRICS
from score_directions import IDS


SCHEDULES = dict(original=SCREEN, balanced=HERE / "balanced")
ARMS = ("global_lead", "local_dynamic")


@torch.inference_mode()
def collect(pool, frame, models):
    output = []
    for start in range(0, len(frame), 12):
        ix = slice(start, start+12)
        f, s, h, combo, y = data_step(pool, ix, "local_dynamic")
        rows = frame.iloc[ix].to_dict("records")
        for arm, fits in models.items():
            labels = [dict(r, architecture=arm) for r in rows]
            terms = {}
            for k, (m, _) in fits.items():
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _, _, pair, free, _ = m(f, s, h, combo)
                terms[k] = pair, free
            for a, (pair, _) in terms.items():
                for b, (_, free) in terms.items():
                    title = f"{a}_pair_{b}_free"
                    output.extend(physical_rows(labels, title, h + pair + free, y, h))
    return pd.DataFrame(output)


def report(df, root):
    df.to_csv(root / "physical_leads.csv.gz", index=False)
    keys = IDS + ["architecture", "lead"]
    results = df.pivot(index=keys, columns="arm", values="mse")
    centre = results.original_pair_original_free
    p = results.balanced_pair_original_free
    f = results.original_pair_balanced_free
    merged = results.balanced_pair_balanced_free
    assert (merged + centre - p - f).abs().max() < 2e-7
    for arm in ARMS:
        a = results.xs(arm, level="architecture").reset_index()
        for k, base in SCHEDULES.items():
            old = pd.read_csv(base / "physical_leads.csv.gz", usecols=IDS + ["lead", "arm", "mse"])
            old = old[old.arm.eq(arm)].drop(columns="arm")
            y = a.merge(old, on=IDS + ["lead"], validate="one_to_one")
            assert len(y) == len(old) == 7440
            assert (y[f"{k}_pair_{k}_free"] - y.mse).abs().max() < 2e-8
    file_keys = ["architecture", "role", "domain", "file", "rate", "arm"]
    values = df.groupby(file_keys)[list(METRICS[:5])].mean()
    for key, scope in (("first", df.lead.eq(1)), ("early5", df.lead.le(5)), ("late5", df.lead.ge(16))):
        values[key] = df[scope].groupby(file_keys).mse.mean()
    files = values.reset_index()
    files.to_csv(root / "files.csv.gz", index=False)
    outputs = []
    for arm, x in files.groupby("architecture"):
        for region, b in [("all_domains", x), *x.groupby("domain")]:
            for mode in set(b.arm) - {"original_pair_original_free"}:
                for value in METRICS:
                    tested = b[b.arm.isin((mode, "original_pair_original_free"))]
                    if measure := paired(tested, value, "arm", mode, "original_pair_original_free"):
                        outputs.append(dict(architecture=arm, cohort=region, intervention=mode, metric=value, **measure))
    pd.DataFrame(outputs).sort_values(["architecture", "cohort", "intervention", "metric"]).to_csv(
        root / "paired.csv", index=False)


def main():
    device()
    native_defaults()
    root = HERE / "component_swap"
    root.mkdir(exist_ok=True)
    pool, frame, source = load_pool(VALID)
    arms = {a: {label: load_model(p, 42, a) for label, p in SCHEDULES.items()} for a in ARMS}
    trace = collect(pool, frame, arms)
    assert len(trace) == 59520 and not trace.duplicated(IDS + ["architecture", "arm", "lead"]).any()
    report(trace, root)
    (root / "receipt.json").write_text(json.dumps(dict(
        code=digest(Path(__file__)), score_sources={k:digest(v / "scores.json") for k,v in SCHEDULES.items()},
        heads={f"{a}_{label}": r["weight"] for a, by_schedule in arms.items() for label, (_, r) in by_schedule.items()},
        true_data_used_in_evaluation_only=True, new_native_calls=0, rows=len(trace), valid=source,
    ), indent=2) + "\n")
    print("Scored", len(trace), "component intervention lead rows with additive risk verification.", flush=True)


if __name__ == "__main__":
    main()
