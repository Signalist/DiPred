"""Offline phase attribution and matched three-seed file-level scoring."""

import json

import pandas as pd
import torch

from analyze_alignment import paired, render
from episode_data import Support
from fit_material import REFERENCES, set_device
from fit_phase import BASE, FIGURES, HERE, OUTPUT, STEPS, restore
from frozen_inputs import load_activity
from kinematics_data import digest
from measured_attention import ID
from phase_directions import dot, field, optimal_coefficient, oracle_shift, shift, vectors
from phase_readout import ARMS, features
from physical_metrics import rows
from projected_phase import short_issues
from revision_data import load_roles
from revision_refs import compare_simple

OUT = HERE / "mechanism"


def pooled():
    seeds = (42, 7, 109)
    table = pd.concat([pd.read_csv(OUTPUT / str(seed) / "physical_files.csv").assign(seed=seed) for seed in seeds])
    ix = ["panel", "stratum", "checkpoint", "role", "domain", "file", "rate", "arm"]
    assert table.groupby(ix).seed.nunique().eq(len(seeds)).all()
    metrics = ["mse", "first", "early5", "late5", "dynamic", "lag1", "lag4", "mean_field", "fluctuation", "fluct_corr"]
    averaged = table.groupby(ix)[metrics].mean().reset_index()
    averaged.to_csv(OUT / "three_seed_file_risk.csv", index=False)
    evidence = []
    for scope, selected in [("pooled", averaged), *((str(seed), table[table.seed.eq(seed)]) for seed in seeds)]:
        for ident, group in selected.groupby(ix[:3]):
            for ref in (*REFERENCES, *ARMS[1:]):
                pair = group[group.arm.isin(("phase", ref))]
                for metric in metrics[:8]:
                    evidence.append(dict(zip(ix[:3], ident), scope=scope, reference=ref, metric=metric,
                                         **paired(pair, metric, "arm", "phase", ref)))
    pd.DataFrame(evidence).to_csv(OUT / "three_seed_paired.csv", index=False)
    curves = pd.concat([pd.read_csv(OUTPUT / str(seed) / "curves.csv").assign(seed=seed) for seed in seeds])
    keys = ["panel", "stratum", "checkpoint", "arm", "lead"]
    assert curves.groupby(keys).seed.nunique().eq(len(seeds)).all()
    curve = curves.groupby(keys).mse.mean().rename("mse").reset_index()
    curve.to_csv(OUT / "three_seed_curves.csv", index=False)
    for (panel, stratum), group in curve[curve.checkpoint.eq(STEPS[-1])].groupby(keys[:2]):
        frames = group.pivot(index="lead", columns="arm", values="mse")
        assert frames.index.tolist() == list(range(1, 21))
        render(frames, FIGURES, OUT / f"{panel}_{stratum}")


def coherent(y, odd, even, block):
    values = (v.unflatten(3, (20 // block, block)).flatten(4) for v in (y, odd, even))
    a, o, e = values
    result = shift(o, e, oracle_shift(a, o, e))
    return result.reshape_as(y)


@torch.inference_mode()
def offline():
    scope = OUTPUT / "42"
    lock = json.loads((scope / "receipt.json").read_text())
    model = restore(scope, "phase", STEPS[-1], lock["weights"])
    data, idx, registered = load_activity("development")
    include = idx.domain.eq("source").to_numpy()
    data = {name: value[include] for name, value in data.items()}
    active = idx.loc[include].assign(panel="activity", shift=-1)
    repeat, meta, archive = load_roles(("source_selection",), ["x", "y", "native", BASE, "empirical"])
    compare_simple(repeat)
    staggered = meta.assign(panel="staggered", stratum="all")
    helper = Support()
    raw = []
    for bank, index in ((data, active), (repeat, staggered)):
        bank["support"] = short_issues(bank["x"], helper)
        evidence, odd, even = features(bank)
        q, _ = model(*evidence["phase"])
        fixed, y = bank[BASE], bank["y"]
        e = vectors(y - fixed)
        actual, reverse = shift(odd, even, q), shift(odd, even, -q)
        best_sign = torch.where(dot(actual, actual) - 2 * dot(e, actual) <= dot(reverse, reverse) - 2 * dot(e, reverse), q, -q)
        direction = odd * q.sign() + even
        magnitude = optimal_coefficient(e, direction, lower=0.)
        variants = dict(fixed=torch.zeros_like(odd), learned=actual, same_weight_odd=q * odd,
                        same_weight_even=q.abs() * even, oracle_sign=shift(odd, even, best_sign),
                        oracle_amplitude=direction * magnitude, oracle_local_clock=shift(odd, even, oracle_shift(e, odd, even)),
                        oracle_five_frame_clock=coherent(e, odd, even, 5),
                        oracle_window_clock=coherent(e, odd, even, 20))
        for arm, increment in variants.items():
            assert torch.isfinite(increment).all()
            raw.extend(rows(index[[*ID, "shift"]].to_dict("records"), arm, fixed + field(increment), y, fixed))
    table = pd.DataFrame(raw)
    assert len(table) == 75 * 9 * 20
    table.to_csv(OUT / "offline_attribution_leads.csv.gz", index=False)
    evidence = []
    for (panel, stratum), group in table.groupby(["panel", "stratum"]):
        for ref in ["fixed", "learned"]:
            for arm in sorted(set(group.arm) - {ref}):
                for label, part in [("all", group), ("first", group[group.lead.eq(1)]),
                                    ("late5", group[group.lead.ge(16)])]:
                    stat = paired(part[part.arm.isin((arm, ref))], "mse", "arm", arm, ref)
                    evidence.append(dict(panel=panel, stratum=stratum, frames=label, arm=arm, reference=ref, **stat))
    pd.DataFrame(evidence).to_csv(OUT / "offline_attribution_paired.csv", index=False)
    stamp = dict(code=digest(HERE / "phase_mechanism.py"), fit_receipt=digest(scope / "receipt.json"),
                 previously_disclosed_activity=registered, previously_disclosed_staggered=archive,
                 evaluated_windows=75, actual_physical_leads=len(table), native_calls=0, confirmation_opened=0)
    (OUT / "receipt.json").write_text(json.dumps(stamp, indent=2) + "\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=("offline", "pooled"))
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.part == "pooled":
        pooled()
    else:
        set_device()
        offline()
