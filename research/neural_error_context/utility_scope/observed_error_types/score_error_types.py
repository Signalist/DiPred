"""Score actual twenty-lead predictions and ground-truth observed restoration."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analyze_alignment import paired, render
from coverage_splits import CYLINDER
from error_type_model import ANCHORS, ARMS, PRETRAINED, observation_example
from fit_error_types import HERE, SCREEN, read_encoder, restore, tensors
from history_basis import native_defaults
from kinematics_data import device, digest
from local_data import load_pool
from physical_metrics import rows as physical_rows
from readout_data import VALID
from score_calibrator import METRICS, REFS
from score_directions import IDS, PRIOR


PREVIOUS = HERE.parent / "observed_innovation" / "screen" / "physical_leads.csv.gz"
KEY = [*IDS, "lead"]
GROUP = ["anchor", "role", "domain", "file", "rate", "seed", "arm"]
DISPLAY = dict(native="Native DiPred", fixed="Frozen anchor", aligned="Aligned restoration",
               translated="Translated restoration", backcast="Learned backcast", displaced_support="Displaced support")


@torch.inference_mode()
def evaluate(pool, table, fitted, observers, seed):
    future, observed = [], []
    for start in range(0, len(table), 12):
        sl = slice(start, start + 12)
        x, h, combo, q, y = tensors(pool, sl)
        tags = [dict(row, seed=seed) for row in table.iloc[sl].to_dict("records")]
        bases = dict(zip(ANCHORS, (h, combo)))
        for name, model in fitted.items():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                forecast, _ = model(x, h, combo, q)
            for anchor, c in bases.items():
                ids = [dict(row, anchor=anchor) for row in tags]
                if name == ARMS[0]:
                    future.extend(physical_rows(ids, "fixed", c, y, c))
                future.extend(physical_rows(ids, name, forecast[anchor], y, c))
        n = len(x)
        kind = torch.tensor(np.arange(start, start+n) % 3, device=x.device)
        strength = x.new_full((n,), .65)
        sign = x.new_tensor((np.arange(start, start+n)//3) % 2 * 2 - 1)
        for task in PRETRAINED:
            context, clean, damaged = observation_example(x, kind, strength, sign, task, (8, -16))
            error_input = (clean - damaged).square().mean((1, 3, 4))
            for arm, encoder in observers.items():
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    estimate, code = encoder(context, damaged)
                error = (estimate - clean).square().mean((1, 3, 4))
                signal = code.float().var(dim=1).mean((-1, -2))
                values = torch.stack((error, error_input, signal), -1).tolist()
                for row, sequence in zip(tags, values):
                    observed.extend(dict(row, task=task, arm=arm, observed_step=j+9,
                                         mse=mse, damaged_mse=initial, code_variance=power)
                                    for j, (mse, initial, power) in enumerate(sequence))
    return pd.DataFrame(future), pd.DataFrame(observed)


def references(future, seed):
    old = pd.read_csv(PREVIOUS, low_memory=False)
    prior = pd.read_csv(PRIOR, low_memory=False)
    fixed = future.query("arm == 'fixed'")
    check = fixed.merge(old.query("arm=='fixed'")[KEY + ["anchor", "mse"]],
                        on=KEY + ["anchor"], validate="one_to_one")
    assert len(check) == len(fixed)
    assert ((check.mse_x - check.mse_y).abs() <= 1e-9 + 1e-7 * check.mse_y).all()
    old = old[old.arm.eq("signed")].assign(arm="observed_innovation", seed=seed)
    prior = prior[prior.arm.isin(REFS) & prior.seed.eq(42)]
    assert not prior.duplicated(KEY + ["arm"]).any()
    joined = fixed[KEY + ["anchor"]].merge(prior.drop(columns="seed"), on=KEY, validate="many_to_many")
    return pd.concat((future, old, joined.assign(seed=seed)), ignore_index=True)


def file_report(data, dest):
    stats = ["mse", "mean_field", "dynamic", "lag1", "lag4", "energy", "dot", "fluctuation", "fluct_corr"]
    f = data.groupby(GROUP)[stats].mean()
    for key, mask in (("first", data.lead.eq(1)), ("early5", data.lead.le(5)), ("late5", data.lead.ge(16))):
        f[key] = data[mask].groupby(GROUP).mse.mean()
    files = f.reset_index()
    files.to_csv(dest / "files.csv.gz", index=False)
    equal_files = files.groupby(["anchor", "seed", "role", "domain", "file", "arm"])[stats].mean()
    equal_files.groupby(level=["anchor", "seed", "domain", "arm"]).mean().to_csv(dest / "absolute_files.csv")
    curves = data.groupby(GROUP + ["lead"]).mse.mean()
    curves = curves.groupby(level=["anchor", "seed", "domain", "rate", "arm", "lead"]).mean().reset_index()
    curves.to_csv(dest / "curves.csv", index=False)
    for (anchor, domain, rate), block in curves.groupby(["anchor", "domain", "rate"]):
        if domain in ("source", CYLINDER):
            shown = block[block.arm.isin(DISPLAY)].pivot(index="lead", columns="arm", values="mse")
            render(shown, DISPLAY, dest / f"{anchor}_{domain}_r{rate}")
    comparisons = []
    for (anchor, seed), frame in files.groupby(["anchor", "seed"]):
        cylinder = frame[frame.domain.eq(CYLINDER)]
        groups = [("all_domains", frame), *frame.groupby("domain"),
                  *((f"cylinder_rate{rate}", part) for rate, part in cylinder.groupby("rate"))]
        for cohort, block in groups:
            for arm in ARMS:
                for ref in sorted(set(block.arm) - {arm}):
                    for metric in (METRICS if arm == "aligned" else ("mse", "lag1", "late5")):
                        result = paired(block[block.arm.isin((arm, ref))], metric, "arm", arm, ref)
                        comparisons.append(dict(anchor=anchor, seed=seed, cohort=cohort, arm=arm,
                                                reference=ref, metric=metric, **result))
    pd.DataFrame(comparisons).to_csv(dest / "paired.csv", index=False)


def main(a):
    device()
    native_defaults()
    pool, table, provenance = load_pool(VALID)
    assert len(table) == 372 and table.groupby(["domain", "file"]).ngroups == 63
    models = {name: restore(a.output, a.seed, name) for name in ARMS}
    encoders = {name: read_encoder(a.output / str(a.seed), name) for name in PRETRAINED}
    future, observed = evaluate(pool, table, {k: v[0] for k, v in models.items()},
                                {k: v[0] for k, v in encoders.items()}, a.seed)
    assert len(future) == 74400 and not future.duplicated(KEY + ["anchor", "arm", "seed"]).any()
    assert len(observed) == 40176 and not observed.duplicated(IDS + ["task", "arm", "observed_step"]).any()
    future.to_csv(a.output / "physical_leads.csv.gz", index=False)
    observed.to_csv(a.output / "observed_leads.csv.gz", index=False)
    file_report(references(future, a.seed), a.output)
    fields = ["role", "domain", "file", "rate", "task", "arm"]
    agg = observed.groupby(fields)[["mse", "damaged_mse", "code_variance"]].mean()
    metrics = agg.groupby(level=["domain", "task", "arm"]).mean()
    metrics["gain_vs_damaged"] = 100 * (1 - metrics.mse / metrics.damaged_mse)
    metrics.to_csv(a.output / "observed_summary.csv")
    (a.output / "scores.json").write_text(json.dumps(dict(
        code=digest(Path(__file__)), physical_leads=len(future), observed_leads=len(observed), seed=a.seed,
        development_identity=provenance, new_native_calls=0, prior=digest(PRIOR), shared_innovation=digest(PREVIOUS),
        trained_weights={k: v[1]["weight"] for k, v in models.items()},
        encoder_weights={k: v[1]["weight"] for k, v in encoders.items()},
    ), indent=2) + "\n")
    print("Scored", len(future), "real physical forecast leads and", len(observed), "observed restoration leads.", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=SCREEN)
    p.add_argument("--seed", type=int, default=42)
    main(p.parse_args())
