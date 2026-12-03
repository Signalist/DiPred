"""Use disjoint next-window measurements to estimate mistakes in action selection."""

import argparse

import numpy as np
import pandas as pd

from .phase_candidate_ranking import ACTIONS, METRICS, R, TAG
from .parent_innovation_denoising_score import gain_difference

KEYS = ["condition", "file", "origin", "t"]


def intervention(actions, choices):
    metric = actions.set_index([*KEYS, "action"])[list(METRICS)].unstack("action").sort_index()
    choice = choices.set_index(KEYS).action.reindex(metric.index)
    fit = metric.next_fit.reindex(columns=ACTIONS).to_numpy()
    lookup = {name: i for i, name in enumerate(ACTIONS)}
    picked = choice.map(lookup).to_numpy()
    family = np.where(picked, (picked-1)//2, -1)
    sign = (picked-1)%2
    opposite = np.where(picked, 1+2*family+1-sign, 0)
    action_id = np.arange(len(ACTIONS))[None, :]
    cases = np.arange(len(picked))
    same_head = (action_id>0)&((action_id-1)//2==family[:, None])
    same_sign = (action_id>0)&((action_id-1)%2==sign[:, None])&(picked[:, None]>0)
    zero = action_id==0
    own = action_id==picked[:, None]
    options = {"as_learned": own, "veto": own|zero, "sign": same_head|own,
               "sign_and_veto": same_head|own|zero, "head": same_sign|own,
               "head_and_veto": same_sign|own|zero, "all": np.ones_like(fit, dtype=bool)}
    choices = {key: np.where(support, fit, np.inf).argmin(1) for key, support in options.items()}
    choices["zero"] = np.zeros_like(picked)
    common = metric.index.to_frame(index=False)
    table = []
    for name, ids in choices.items():
        values = common.assign(intervention=name, action=np.asarray(ACTIONS)[ids])
        for col in METRICS:
            values[col] = metric[col].reindex(columns=ACTIONS).to_numpy()[cases, ids]
        table.append(values)
    held = metric.next_held.reindex(columns=ACTIONS).to_numpy()
    facts = common.assign(selected=choice.to_numpy(), fit_can_veto=fit[cases, picked]>fit[:, 0],
                          fit_can_flip=fit[cases, picked]>fit[cases, opposite],
                          held_can_veto=held[cases, picked]>held[:, 0],
                          held_can_flip=held[cases, picked]>held[cases, opposite])
    return pd.concat(table, ignore_index=True), facts


def run(seed):
    actions = pd.read_csv(R/f"{TAG}_{seed}_actions.csv.gz")
    decisions = pd.read_csv(R/f"{TAG}_{seed}_selections.csv.gz").query('selection=="rank_next"')
    report, files, geometry = [], [], []
    for split, sample in actions.groupby("split"):
        values, facts = intervention(sample, decisions[decisions.split.eq(split)])
        files.append(values.assign(split=split))
        geometry.append(facts.assign(split=split))
        for field in ("current_full", "next_held", "next_full"):
            metrics = values.groupby(["condition", "file", "intervention"])[field].mean().unstack()
            for arm in metrics:
                if arm=="zero":
                    continue
                for control in ("zero", "as_learned"):
                    if arm==control:
                        continue
                    result = gain_difference((-metrics).assign(field_energy=metrics[control]), arm, control)
                    report.append(dict(seed=seed, split=split, metric=field, intervention=arm, control=control, **result))
    pd.concat(files).to_csv(R/f"{TAG}_{seed}_factorial_files.csv.gz", index=False)
    pd.concat(geometry).to_csv(R/f"{TAG}_{seed}_decision_audit.csv", index=False)
    table = pd.DataFrame(report)
    table.to_csv(R/f"{TAG}_{seed}_factorial_paired.csv", index=False)
    print(table.query('split=="dev" and metric=="next_held" and control=="zero"').round(6).to_string(index=False))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    run(parser.parse_args().seed)
