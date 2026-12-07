"""Measure frozen response to replacing only the auxiliary forecast."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from canonical_fields import configuration, source
from fit_coordinate import ARMS, BASE, OUT as FIT, PURE, ROOT, STEPS, restore
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure


OUT = ROOT / "intervention"
ARMS_TO_TEST = ("fixed", "cross_residual", "cross_common", "seen_residual", "seen_common")
ALTERNATIVES = (PURE, "strict_full")
KEYS = ["panel", "fold", "file", "group", "boundary", "rate", "checkpoint", "arm", "lead"]


def mean_field(field):
    return field.mean((1, 3, 4))


def fluctuation(field):
    return field - field.mean(2, keepdim=True)


@torch.inference_mode()
def forecast(legal, ids, model, arm):
    """Issue from observations and already-issued point predictions."""
    _, add_to_auxiliary, use_native, use_support, pure = ARMS[arm]
    assert not pure
    center = legal["refs"][BASE][ids]
    out = {}
    for name in (BASE, *ALTERNATIVES):
        anchor = legal["refs"][name][ids]
        args = configuration(legal, ids, center, anchor, use_native, use_support)
        step, state = model(*args, "parallel")
        out[name] = (step + (anchor if add_to_auxiliary else center), step, state, anchor)
    return out


def measures(issued, truth):
    standard, standard_step, standard_state, center = issued[BASE]
    spatial = fluctuation(truth)
    stats = {}
    for key, (point, step, state, anchor) in issued.items():
        shift, d = point-standard, step-standard_step
        anchor_shift = anchor-center
        residual = truth-standard
        moving = fluctuation(point)
        stats[key] = dict(
            mse=mean_field((point-truth).square()),
            standard_mse=mean_field(residual.square()),
            center_mse=mean_field((center-truth).square()),
            correction_energy=mean_field((point-center).square()),
            correction_twice_dot=mean_field(2*(truth-center)*(point-center)),
            output_shift_energy=mean_field(shift.square()),
            head_shift_energy=mean_field(d.square()),
            moving_shift_energy=mean_field(fluctuation(shift).square()),
            anchor_shift_energy=mean_field(anchor_shift.square()),
            head_anchor_dot=mean_field(d*anchor_shift),
            state_shift_energy=mean_field((state-standard_state).square()),
            movement_twice_dot=mean_field(2*residual*shift),
            dynamic_mse=mean_field((moving-spatial).square()),
            predicted_fluctuation_energy=mean_field(moving.square()),
            truth_fluctuation_energy=mean_field(spatial.square()),
            fluctuation_dot=mean_field(moving*spatial),
        )
    return {k: {name: value.cpu().numpy() for name, value in terms.items()} for k, terms in stats.items()}


def summarize(raw):
    partitions = (("full", raw), ("first", raw[raw.lead.eq(1)]),
                  ("early5", raw[raw.lead.le(5)]), ("late5", raw[raw.lead.ge(16)]))
    header = ["panel", "checkpoint", "arm", "replacement"]
    values = list(raw.columns[len(KEYS)+1:])
    result = []
    for view, data in partitions:
        files = data.groupby([*header, "group", "file", "rate"], as_index=False)[values].mean()
        by_rate = files.groupby([*header, "rate"], as_index=False)[values].mean()
        macro = by_rate.groupby(header, as_index=False)[values].mean().assign(rate=0)
        stats = pd.concat((macro, by_rate), ignore_index=True)
        rho = (stats.predicted_fluctuation_energy * stats.truth_fluctuation_energy).pow(.5)
        norms = stats.anchor_shift_energy.replace(0, np.nan)
        gain_by_rate = by_rate.assign(
            replacement_gain_pct=100*(1-by_rate.mse/by_rate.standard_mse),
            center_gain_pct=100*(1-by_rate.mse/by_rate.center_mse),
        )
        macro_gain = gain_by_rate.groupby(header, as_index=False)[["replacement_gain_pct", "center_gain_pct"]].mean()
        gain = pd.concat((macro_gain.assign(rate=0), gain_by_rate), ignore_index=True)
        stats = stats.merge(gain[[*header, "rate", "replacement_gain_pct", "center_gain_pct"]], on=[*header, "rate"])
        result.append(stats.assign(view=view, head_anchor_projection=stats.head_anchor_dot/norms,
                      relative_movement=(stats.output_shift_energy/norms).pow(.5),
                      relative_head_movement=(stats.head_shift_energy/norms).pow(.5),
                      fluctuation_correlation=stats.fluctuation_dot/rho.replace(0,np.nan)))
    return pd.concat(result, ignore_index=True)


def main():
    configure()
    torch.set_num_threads(4)
    folder = FIT/"42"
    fit_receipt = folder/"receipt.json"
    receipt = read_json(fit_receipt)
    physical = folder/"physical_leads.csv.gz"
    assert sha_file(physical) == receipt["products"][physical.name]
    data, records, stamps = source()
    definition = folder/"definition.json"
    assert sha_file(definition) == receipt["definition"] and stamps == read_json(definition)["sources"]
    rows = []
    for fold, (_, held, _, _) in records.items():
        panels = [("old", data["old"], held)]
        if fold == 0:
            panels.append(("expanded", data["expanded"], list(range(len(data["expanded"]["x"])))))
        for arm in ARMS_TO_TEST:
            model_dir = folder/str(fold)/arm
            assert sha_file(model_dir/"receipt.json") == receipt["fits"][f"{fold}/{arm}"]
            for step in STEPS:
                net = restore(model_dir, step)
                for name, panel, windows in panels:
                    legal = {k: panel[k] for k in ("x", "refs", "support", "rate")}
                    for i in range(0, len(windows), 8):
                        ids = windows[i:i+8]
                        fields = forecast(legal, ids, net, arm)
                        metrics = measures(fields, panel["y"][ids])
                        for key, values in metrics.items():
                            for j, r in enumerate(panel["rows"].iloc[ids].to_dict("records")):
                                rows.extend(dict(panel=name, fold=fold, file=r["file"], group=r["group"],
                                    boundary=r["boundary"], rate=r["rate"], checkpoint=step, arm=arm,
                                    lead=t+1, replacement=key, **{k: v[j, t] for k, v in values.items()}) for t in range(20))
            print(f"Fold {fold} completed {arm}", flush=True)
    raw = pd.DataFrame(rows)
    prior = pd.read_csv(physical)
    original = raw[raw.replacement.eq(BASE)][[*KEYS, "mse"]]
    paired = original.merge(prior[[*KEYS, "mse"]], on=KEYS, validate="one_to_one")
    assert len(original) == len(paired)
    delta = (paired.mse_x-paired.mse_y).abs().max()
    movement_gap = (raw.mse-raw.standard_mse-raw.output_shift_energy+raw.movement_twice_dot).abs().max()
    correction_gap = (raw.mse-raw.center_mse-raw.correction_energy+raw.correction_twice_dot).abs().max()
    assert max(delta, movement_gap, correction_gap) < 1e-8
    assert raw.groupby([k for k in KEYS if k != "lead"]+["replacement"]).lead.nunique().eq(20).all()
    OUT.mkdir(exist_ok=True)
    raw.to_csv(OUT/"physical_response.csv.gz", index=False, compression=GZIP)
    summary = summarize(raw)
    summary.to_csv(OUT/"response_summary.csv", index=False)
    write(OUT/"receipt.json", dict(code=sha_file(Path(__file__)), fit=sha_file(fit_receipt), protocol=sha_file(ROOT/"INTERVENTION.md"),
        maximum_original_mse_gap=float(delta), maximum_movement_decomposition_gap=float(movement_gap),
        maximum_total_decomposition_gap=float(correction_gap), seed=42, updates=0, new_native_denoises=0,
        new_confirmation_opened=0, windows=raw[["panel","file","boundary","rate"]].drop_duplicates().shape[0],
        products={p.name: sha_file(p) for p in OUT.iterdir() if p.name != "receipt.json"}))
    columns = ["panel", "arm", "replacement", "relative_movement", "head_anchor_projection", "replacement_gain_pct", "center_gain_pct"]
    print(summary.query("rate==0 & checkpoint==480 & view=='full'")[columns].round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
