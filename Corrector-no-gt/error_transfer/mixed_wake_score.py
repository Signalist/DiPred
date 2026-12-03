"""Pair matched source-mixture ablations on the original DiPred development histories."""
import argparse

import pandas as pd
import torch

from flow import CHECKPOINT, Native, sha
from .conditional_window_score import BATCH, rollout_rows, timing_rows
from .data import Episodes
from .full_residual_train import atomic_save
from .history_perturbation_score import aggregate
from .mixed_wake_dynamics import TAG as DYNAMIC_TAG, load as load_dynamics
from .mixed_wake_supervision import ARMS, ARCHITECTURES, R, SOURCES, TAG, paths, trained
from .output_residual_score import save
from .parent_innovation_denoising_score import gain_difference
from .temporal_difference_attention import TAG as PRIOR, model_for as prior

KEYS = ["condition", "file", "origin", "lo", "hi"]
SCORES = ("mse", "within", "evolving", "constant")


def release_path(seed, arm):
    selected, _, _ = paths(seed, arm)
    return selected.with_name(selected.stem + "_terminal.pt")


def evaluate(native, dev, seed, dynamics=False):
    tag = DYNAMIC_TAG if dynamics else TAG
    configs, models = [], {}
    for arm in ARCHITECTURES if dynamics else ARMS:
        if dynamics:
            model, info = load_dynamics(native, seed, arm)
            arm = f"{arm}_dynamics"
            info.update(arm=arm, deployment_bytes=info["bytes"], deployment_sha256=info["sha256"])
        else:
            model, info = trained(native, seed, arm)
            bank = release_path(seed, arm)
            state = torch.load(paths(seed, arm)[1], map_location="cpu", weights_only=False)
            if not bank.exists():
                atomic_save(dict(config=state["config"], model=state["model"], step=state["step"],
                                 training_state=info["sha256"]), bank)
            export = torch.load(bank, map_location="cpu", weights_only=False)
            assert export["training_state"] == info["sha256"] and export["config"] == state["config"]
            info.update(deployment_bytes=bank.stat().st_size, deployment_sha256=sha(bank))
        configs.append(info)
        models[arm] = model, info["deployment_sha256"], info["deployment_bytes"]
        table, changes = rollout_rows(native, dev, model)
        for key, rows in (("parts", table), ("motion", changes)):
            out = R / f"{tag}_{seed}_{arm}_{key}.csv.gz"
            save(rows, out, {**info, "sha256": info["deployment_sha256"]})
        print("scored", arm, len(table), len(changes), flush=True)
    pd.DataFrame(configs).to_csv(R / f"{tag}_{seed}_budget.csv", index=False)
    x = dev.load(dev.cases(200, "dev")[:1], 0).contiguous()
    timing = timing_rows(native, seed, models, x)
    timing.to_csv(R / f"{tag}_{seed}_runtime.csv", index=False)


def load_report(seed):
    configs = pd.read_csv(R / f"{TAG}_{seed}_budget.csv").set_index("arm")
    assert len(configs) == len(ARMS) and configs.calls.nunique() == 1 and configs.schedule.nunique() == 1
    tables = {}
    for arm in ARMS:
        data = pd.read_csv(R / f"{TAG}_{seed}_{arm}_parts.csv.gz")
        assert len(data) == 144 and data.batch_size.eq(BATCH).all()
        assert data.weight_sha256.eq(configs.loc[arm, "deployment_sha256"]).all()
        tables[arm] = data
    naked = pd.read_csv(R / f"{PRIOR}_no_corrector_parts.csv.gz")
    assert len(naked) == 144 and naked.weight_sha256.eq(sha(CHECKPOINT)).all()
    tables["no_corrector"] = naked
    previous = pd.read_csv(R / f"{PRIOR}_{seed}_ordered_normal_parts.csv.gz")
    _, meta = prior(None, seed, "ordered")
    assert len(previous) == 144 and previous.weight_sha256.eq(meta["sha256"]).all()
    tables["initial_ordered"] = previous
    return tables


def scores(seed, dynamics=False):
    tables = load_report(seed)
    periods, paired = [], []
    comparisons = [(f"{a}_mixed", f"{a}_airfoil") for a in ARCHITECTURES]
    comparisons += [(f"{a}_{d}", f"{b}_{d}") for d in SOURCES
                    for a, b in (("ordered", "simple"), ("fixed", "simple"), ("ordered", "fixed"))]
    comparisons += [("ordered_mixed", "initial_ordered"), ("ordered_mixed", "no_corrector")]
    if dynamics:
        spending = pd.read_csv(R / f"{TAG}_{seed}_budget.csv")
        added = pd.read_csv(R / f"{DYNAMIC_TAG}_{seed}_budget.csv")
        assert set(added.calls) == set(spending.calls) and set(added.schedule) == set(spending.schedule)
        assert set(added.external_calls) == {spending.external_calls.max()}
        for row in added.itertuples(index=False):
            table = pd.read_csv(R / f"{DYNAMIC_TAG}_{seed}_{row.arm}_parts.csv.gz")
            assert len(table) == 144 and table.weight_sha256.eq(row.sha256).all()
            assert table.batch_size.eq(BATCH).all()
            tables[row.arm] = table
            for domain in SOURCES:
                comparisons.append((row.arm, row.arm.replace("dynamics", domain)))
        comparisons += [("ordered_dynamics", "fixed_dynamics"), ("ordered_dynamics", "simple_dynamics"),
                        ("ordered_dynamics", "initial_ordered")]
    for metric in SCORES:
        joined = None
        for arm, table in tables.items():
            component = table[KEYS + [metric]].rename(columns={metric: arm})
            joined = component if joined is None else joined.merge(component, on=KEYS, validate="one_to_one")
        for (lo, hi), cases in joined.groupby(["lo", "hi"]):
            by_re = aggregate(cases, list(tables))
            periods.extend(dict(seed=seed, metric=metric, lo=lo, hi=hi, condition=re, **row.to_dict())
                           for re, row in [("equal_Re", by_re.mean()), *by_re.iterrows()])
            grouped = cases.groupby(["condition", "file"])[list(tables)].mean()
            for a, b in comparisons:
                if grouped[b].eq(0).all():
                    continue
                scores = (-grouped).assign(field_energy=grouped[b])
                paired.append(dict(seed=seed, metric=metric, lo=lo, hi=hi, candidate=a, control=b,
                                   **gain_difference(scores, a, b)))
            if grouped.simple_airfoil.eq(0).all():
                continue
            differences = pd.DataFrame(dict(
                mixed_advantage=grouped.fixed_mixed - grouped.ordered_mixed,
                airfoil_advantage=grouped.fixed_airfoil - grouped.ordered_airfoil,
                field_energy=grouped.simple_airfoil))
            paired.append(dict(seed=seed, metric=metric, lo=lo, hi=hi, candidate="mixed_advantage",
                               control="airfoil_advantage",
                               **gain_difference(differences, "mixed_advantage", "airfoil_advantage")))
            if dynamics:
                extra = differences.assign(
                    dynamics_advantage=grouped.fixed_dynamics - grouped.ordered_dynamics)
                for reference in ("mixed_advantage", "airfoil_advantage"):
                    paired.append(dict(seed=seed, metric=metric, lo=lo, hi=hi, candidate="dynamics_advantage",
                                       control=reference, **gain_difference(extra, "dynamics_advantage", reference)))
    report = pd.DataFrame(paired)
    tag = DYNAMIC_TAG if dynamics else TAG
    report.to_csv(R / f"{tag}_{seed}_paired.csv", index=False)
    pd.DataFrame(periods).to_csv(R / f"{tag}_{seed}_primary.csv", index=False)
    print(report.query('metric == "mse" and lo == 21 and hi == 200').round(6).to_string(index=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("all", "score", "summary"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dynamics", action="store_true")
    args = p.parse_args()
    if args.task in ("all", "score"):
        evaluate(Native(), Episodes("dipred", "dev"), args.seed, dynamics=args.dynamics)
    if args.task in ("all", "summary"):
        scores(args.seed, dynamics=args.dynamics)
