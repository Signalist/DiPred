"""Ask if a differently generated legal support state improves actual future risk."""

import json

import numpy as np
import pandas as pd
import torch

from analyze_alignment import paired, render
from episode_data import Support
from fit_material import METRICS, REFERENCES, fixed_scales, set_device
from fit_prefix_aux import HERE, OUT as AUX, load, sources, training_roles
from kinematics_data import digest
from measured_attention import ID, available, batches, train
from issue_measured import restore
from physical_metrics import rows
from projected_phase import CUTS, short_issues
from revision_data import load_roles
from revision_refs import compare_simple

OUT = HERE / "residual"
BASE = "simple_refit"
SEED = 42
STEPS = (360, 720)
ARMS = {
    "fforma_signed": ("fforma", "signed_native"),
    "aux_held_signed": ("aux_held", "signed_native"),
    "aux_seen_signed": ("aux_seen", "signed_native"),
    "aux_held_mispaired": ("aux_held", "mispaired_native"),
    "aux_held_motion": ("aux_held", "motion_native"),
    "aux_held_history_query": ("aux_held", "signed_history"),
}
LABELS = dict(native="Native DiPred", simple_refit="Frozen SimpleRes", ordinary_logit="Ordinary combination",
              fforma_signed="FFORMA support", aux_held_signed="File-held auxiliary support",
              aux_seen_signed="File-seen aux support", aux_held_mispaired="Mismatched support",
              aux_held_motion="Matched motion", aux_held_history_query="History query")


@torch.inference_mode()
def observed_errors(x, auxiliary):
    return torch.cat([x[:, :, cut:cut+4]-torch.cat([auxiliary(v)[:, :, :4] for v in x[:, :, :cut].split(24)])
                      for cut in CUTS], dim=2)


def crossfitted(bank, index, folds, weights):
    size = (len(index), 2, 12, 32, 64)
    x = bank["x"]
    held, seen = x.new_empty(size), x.new_empty(size)
    visits = np.zeros(len(index), dtype=np.int64)
    for fold, paths in enumerate(folds):
        mask = index.file.isin(paths).to_numpy()
        inside = (fold+1) % len(folds)
        exact = set(index.file[mask])
        assert exact.isdisjoint(weights[fold]["files"]) and exact <= set(weights[inside]["files"])
        held[mask] = observed_errors(x[mask], load(fold, weights[fold]))
        seen[mask] = observed_errors(x[mask], load(inside, weights[inside]))
        visits[mask] += 1
    assert (visits == 1).all() and held.isfinite().all() and seen.isfinite().all()
    return dict(aux_held=held, aux_seen=seen, fforma=bank["support"])


def features(bank, supports, arm):
    key, kind = ARMS[arm]
    return available(dict(bank, support=supports[key]), kind)


@torch.inference_mode()
def evaluate(bank, index, receipt, auxiliary, published):
    shared = observed_errors(bank["x"], auxiliary)
    supports = dict(aux_held=shared, aux_seen=shared, fforma=bank["support"])
    target, base = (bank[k] for k in ("y", BASE))
    metadata = index[[*ID, "shift"]].to_dict("records")
    out = []
    refs = (*REFERENCES, "linear", "strong_direct", "ordinary_ridge") if published else REFERENCES
    for arm in refs:
        fixed = rows(metadata, arm, bank[arm], target, base)
        for step in STEPS:
            out.extend(dict(r, checkpoint=step) for r in fixed)
    for arm, (_, kind) in ARMS.items():
        view = features(bank, supports, arm)
        for step in STEPS:
            engine = restore(arm, OUT, step)
            res = torch.cat([engine(*(v[n:n+12] for v in view), kind)[0] for n in range(0, len(index), 12)])
            out.extend(dict(r, checkpoint=step) for r in rows(metadata, arm, base+res, target, base))
    return pd.DataFrame(out)


def report(table):
    assert not table.duplicated([*ID, "shift", "arm", "checkpoint", "lead"]).any()
    assert table.groupby([*ID, "shift", "arm", "checkpoint"]).lead.nunique().eq(20).all()
    table.to_csv(OUT / "physical_leads.csv.gz", index=False)
    t = table.assign(first=table.mse.where(table.lead.eq(1)), early5=table.mse.where(table.lead.le(5)),
                     late5=table.mse.where(table.lead.ge(16)))
    keys = ["panel", "stratum", "checkpoint", "role", "domain", "file", "rate", "arm"]
    values = t.groupby(keys)[list(METRICS)].mean().reset_index()
    values.to_csv(OUT / "physical_files.csv", index=False)
    results = []
    for ident, group in values.groupby(keys[:3]):
        for arm in ("aux_held_signed", "aux_seen_signed", "fforma_signed"):
            for ref in sorted(set(group.arm)-{arm}):
                compare = group[group.arm.isin((arm, ref))]
                for metric in METRICS[:8]:
                    r = paired(compare, metric, "arm", arm, ref)
                    results.append(dict(zip(keys[:3], ident), arm=arm, reference=ref, metric=metric, **r))
    pd.DataFrame(results).to_csv(OUT/"paired.csv",index=False)
    curve = t.groupby([*keys, "lead"]).mse.mean().groupby(level=[*keys[:3], "arm", "lead"]).mean().reset_index()
    curve.to_csv(OUT/"curves.csv", index=False)
    for (panel, stratum), g in curve[curve.checkpoint.eq(STEPS[-1])].groupby(keys[:2]):
        m = g.pivot(index="lead", columns="arm", values="mse")
        assert m.index.tolist()==list(range(1,21))
        render(m, LABELS, OUT/f"{panel}_{stratum}")


def main():
    set_device()
    OUT.mkdir(exist_ok=True)
    aux = json.loads((AUX/"receipt.json").read_text())
    fit, index, dev, dev_index, registered = sources()
    folds, omitted = training_roles(index)
    assert folds==aux["folds"] and omitted==aux["unused_train_files"]
    selected = ~index.file.isin(omitted).to_numpy()
    fit = {k: v[selected] for k, v in fit.items()}
    index = index[selected].reset_index(drop=True)
    assert index.file.nunique()==28 and set(index.file).isdisjoint(dev_index.file)
    supports = crossfitted(fit, index, folds, aux["models"])
    raw, other_index, staggered = load_roles(("source_selection",), ["x", "y", *REFERENCES, "linear", "strong_direct", "ordinary_ridge"])
    compare_simple(raw)
    raw["support"] = short_issues(raw["x"], Support())
    other_index = other_index.assign(panel="staggered", stratum="all")
    assert set(dev_index.file)==set(other_index.file)
    schedule = batches(index, SEED, STEPS[-1])
    scale = fixed_scales(fit,index)["source"]
    runs = {}
    for arm in ARMS:
        packed = features(fit,supports,arm)
        runs[arm]=train(OUT,arm,packed,fit[BASE],fit["y"],schedule,SEED,scale,STEPS)
    assert len({info["draws_sha256"] for info in runs.values()})==1
    initial = dict(training=runs)
    (OUT/"receipt.json").write_text(json.dumps(initial,indent=2)+"\n")
    model=load(0,aux["models"][0])
    table=pd.concat((evaluate(dev,dev_index.assign(shift=-1),initial,model,False),
                     evaluate(raw,other_index,initial,model,True)),ignore_index=True)
    report(table)
    stamp=dict(**initial, auxiliary_receipt=digest(AUX/"receipt.json"), code=digest(HERE/"fit_residual_support.py"),
               frozen_auxiliary_fold=0, train_originals=index.file.nunique(), train_windows=len(index),
               held_originals=dev_index.file.nunique(), held_ordinary_windows=len(dev_index), held_staggered_windows=len(other_index),
               training_scale=scale, native_calls=0, registered=registered, staggered_archive=staggered,
               raw_physical_rows=len(table), independent_confirmation_opened=0)
    (OUT/"receipt.json").write_text(json.dumps(stamp,indent=2)+"\n")
    print("Verified",len(table),"actual future errors with train-file exposure matched",flush=True)


if __name__ == "__main__":
    main()
