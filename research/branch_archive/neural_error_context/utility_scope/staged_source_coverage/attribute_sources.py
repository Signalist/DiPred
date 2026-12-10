"""Fit two single-family schedules and score the original four-cell intervention."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from assembled_packets import load_common
from audit_coverage import write
from audit_exact_originals import draws, interval
from causal_transport import fit
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from kinematics_data import digest

from fit_coverage import BASE, DIRECT, HERE, OUT as FIT, SEED, evaluate
from score_replication import GROUPS, file_metrics, load, stages
from score_coverage import METRICS, action_terms

OUT = HERE / "source_attribution"
FAMILIES = {"cylinder_only": "numerical_cylinder", "fsi_only": "numerical_fsi"}
OLD, MIXED = "same_domain", "new_domain"


def schedules():
    old, mixed = [pd.read_csv(FIT / f"{k}_schedule.csv.gz", low_memory=False) for k in (OLD, MIXED)]
    changed = old.input_sha256.ne(mixed.input_sha256)
    assert changed.sum() == 472
    assert old[["step", "slot"]].equals(mixed[["step", "slot"]])
    masks = {k: changed & mixed.domain.eq(v) for k, v in FAMILIES.items()}
    assert sum(masks.values()).eq(changed).all()
    assert all(m.sum() == 236 for m in masks.values())
    for name, mask in masks.items():
        cases = old.copy()
        cases.loc[mask] = mixed.loc[mask]
        cases["changed_against_old_resample"] = mask
        cases.to_csv(OUT / f"{name}_schedule.csv.gz", index=False, compression=GZIP)
    return {name: v.to_numpy().reshape(-1, 8) for name, v in masks.items()}


def interaction(files):
    result = []
    rng, exact = np.random.default_rng(501222), {}
    labels = GROUPS[:4]
    for group, frame in files.groupby(labels):
        p = frame.pivot(index="file", columns="arm", values=METRICS[:-1])
        n = len(p)
        for metric in METRICS[:-1]:
            q = p[metric]
            values = (q.cylinder_only + q.fsi_only - q[MIXED]).to_numpy()
            baseline = q[OLD].to_numpy()
            pct = 100 * (values.mean() / baseline.mean() - 1)
            if 3 <= n <= 10 and group[3] == "pooled":
                if n not in exact:
                    exact[n] = draws(n)
                # Negate the additive risk reduction to obtain a positive synergy.
                lo, hi = -interval(values, baseline, *exact[n])[::-1]
            elif n >= 3:
                indices = rng.integers(n, size=(3500, n))
                gain = 100 * (values[indices].mean(1) / baseline[indices].mean(1) - 1)
                lo, hi = np.quantile(gain, [.025, .975])
            else:
                lo, hi = np.nan, np.nan
            result.append(dict(zip(labels, group), metric=metric, files=n,
                               additive_mse_synergy=np.mean(values - baseline),
                               synergy_pct_of_same_domain=pct, group_lo=lo, group_hi=hi))
    pd.DataFrame(result).to_csv(OUT / "interaction.csv", index=False)


def main():
    setup()
    OUT.mkdir(exist_ok=True)
    data, y, w, ref, held, opened, identity = load_common(FIT)
    masks = schedules()
    write(OUT / "definition.json", dict(packet=identity, fit=digest(FIT / "receipt.json"),
                                       protocol=digest(HERE / "ATTRIBUTION_PROTOCOL.md"),
                                       code=digest(Path(__file__)), seed=SEED,
                                       masks={name: int(mask.sum()) for name, mask in masks.items()}))
    definition = digest(OUT / "definition.json")
    heads, frames, edges = {}, [], []
    for name, mask in masks.items():
        choices = np.where(mask, ref[MIXED], ref[OLD])
        assert torch.equal(w[choices], w[ref[OLD]])
        fit(OUT / name, data, y, w, choices, DIRECT, SEED, definition)
        heads[name] = digest(OUT / name / "receipt.json")
        evaluate(name, data, OUT / name, held, opened, SEED, frames, edges)
        print(name, "complete", flush=True)

    new = pd.DataFrame(frames)
    new.to_csv(OUT / "physical_leads.csv.gz", index=False, compression=GZIP)
    pd.concat(edges, ignore_index=True).to_csv(OUT / "edges.csv.gz", index=False, compression=GZIP)
    prior = load(FIT)
    raw = pd.concat((new, prior[prior.arm.isin((OLD, MIXED, BASE))]), ignore_index=True)
    files = file_metrics(raw).assign(seed=str(SEED))
    assert not files.duplicated(GROUPS).any()
    files.to_csv(OUT / "files.csv.gz", index=False, compression=GZIP)
    print(stages(files, tuple(FAMILIES), (OLD, MIXED, BASE), "source_attribution_paired.csv", output=OUT)
          .query('domain in ["numerical_cylinder","numerical_fsi"] and checkpoint==480 and rate=="pooled" and metric=="mse"')
          [["domain","arm","reference","effect_pct"]].round(4).to_string(index=False))
    interaction(files)
    action_terms(raw, OUT)
    save(OUT, definition=definition, updates=960, fits=heads, new_native_denoises=0, new_confirmation_opened=0)


if __name__ == "__main__":
    main()
