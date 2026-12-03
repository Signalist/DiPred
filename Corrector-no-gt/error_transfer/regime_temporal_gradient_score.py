"""Match terminal training budgets and score complete autonomous trajectories."""
import argparse

import pandas as pd

from flow import CHECKPOINT, Native, sha
from .conditional_window_score import BATCH, rollout_rows, timing_rows
from .data import Episodes
from .history_perturbation_score import aggregate
from .output_residual_score import save
from .parent_innovation_denoising_score import gain_difference
from .regime_temporal_gradients import ARMS, R, TAG, load
from .temporal_difference_attention import TAG as PRIOR, model_for as prior

KEYS = ["condition", "file", "origin", "lo", "hi"]
METRICS = ("mse", "within", "evolving", "constant")
COMPARISONS = (("ordered_grouped", "ordered_plain"), ("ordered_grouped", "ordered_mixed"),
               ("ordered_mixed", "ordered_plain"), ("simple_grouped", "simple_plain"),
               ("ordered_grouped", "simple_grouped"), ("ordered_plain", "simple_plain"),
               ("ordered_grouped", "initial_ordered"), ("ordered_grouped", "no_corrector"))


def score(native, dev, seed):
    budgets, models = [], {}
    for arm in ARMS:
        model, meta = load(native, seed, arm)
        models[arm] = model, meta["sha256"], meta["size"]
        budgets.append(meta)
        parts, motion = rollout_rows(native, dev, model)
        save(parts, R/f"{TAG}_{seed}_{arm}_parts.csv.gz", meta)
        save(motion, R/f"{TAG}_{seed}_{arm}_motion.csv.gz", meta)
        print(arm, len(parts), len(motion), flush=True)
    pd.DataFrame(budgets).to_csv(R/f"{TAG}_{seed}_budget.csv", index=False)
    x = dev.load(dev.cases(200, "dev")[:1], 0).contiguous()
    elapsed = timing_rows(native, seed, models, x)
    elapsed.to_csv(R/f"{TAG}_{seed}_runtime.csv", index=False)
    print(elapsed.groupby("arm").median(numeric_only=True).round(5).to_string(), flush=True)


def summaries(seed):
    budget = pd.read_csv(R/f"{TAG}_{seed}_budget.csv").set_index("arm")
    assert len(budget) == len(ARMS) and budget.calls.nunique() == budget.schedule.nunique() == 1
    assert budget.evaluations.nunique() == 1
    tables = {}
    for arm in ARMS:
        tab = pd.read_csv(R/f"{TAG}_{seed}_{arm}_parts.csv.gz")
        assert len(tab) == 144 and tab.batch_size.eq(BATCH).all()
        assert tab.weight_sha256.eq(budget.loc[arm,"sha256"]).all()
        tables[arm] = tab
    tables["no_corrector"] = pd.read_csv(R/f"{PRIOR}_no_corrector_parts.csv.gz")
    previous = pd.read_csv(R/f"{PRIOR}_{seed}_ordered_normal_parts.csv.gz")
    _, old = prior(None, seed, "ordered")
    assert previous.weight_sha256.eq(old["sha256"]).all()
    assert len(tables["no_corrector"]) == 144 and tables["no_corrector"].weight_sha256.eq(sha(CHECKPOINT)).all()
    tables["initial_ordered"] = previous
    details, summaries = [], []
    for metric in METRICS:
        joint = tables["no_corrector"][KEYS + [metric]].rename(columns={metric: "no_corrector"})
        for arm, table in tables.items():
            if arm != "no_corrector":
                joint = joint.merge(table[KEYS+[metric]].rename(columns={metric:arm}), on=KEYS, validate="one_to_one")
        for (lo, hi), part in joint.groupby(["lo","hi"]):
            stats = aggregate(part, list(tables))
            details.extend(dict(seed=seed, metric=metric, lo=lo, hi=hi, condition=k, **v.to_dict())
                           for k, v in [("equal_Re", stats.mean()), *stats.iterrows()])
            group = part.groupby(["condition","file"])[list(tables)].mean()
            for arm, control in COMPARISONS:
                if group[control].eq(0).all():
                    continue
                q = (-group).assign(field_energy=group[control])
                summaries.append(dict(seed=seed, metric=metric, lo=lo, hi=hi, arm=arm, control=control,
                                      **gain_difference(q, arm, control)))
            if not group.simple_plain.eq(0).all():
                q = pd.DataFrame(dict(a=group.simple_grouped-group.ordered_grouped,
                                      b=group.simple_plain-group.ordered_plain, field_energy=group.simple_plain))
                summaries.append(dict(seed=seed, metric=metric, lo=lo, hi=hi, arm="grouped_advantage",
                                      control="plain_advantage", **gain_difference(q, "a", "b")))
    main = pd.DataFrame(summaries)
    main.to_csv(R/f"{TAG}_{seed}_paired.csv", index=False)
    pd.DataFrame(details).to_csv(R/f"{TAG}_{seed}_primary.csv", index=False)
    print(main.query('metric=="mse" and lo==21 and hi==200').round(6).to_string(index=False), flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("all", "score", "summary"))
    p.add_argument("--seed", type=int, default=42)
    args=p.parse_args()
    if args.task in ("all","score"):
        score(Native(), Episodes("dipred","dev"), args.seed)
    if args.task in ("all","summary"):
        summaries(args.seed)
