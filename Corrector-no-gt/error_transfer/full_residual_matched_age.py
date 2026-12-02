"""Compare autonomous forecasts of identical source targets from prefixes of different ages."""
import numpy as np
import pandas as pd
import torch

from .data import Episodes, ROOT, groups
from .full_residual_score import build
from wake_audit.evaluate import configure

WINDOW = 20
AGES = (1, 2, 3, 5, 10)
ARMS = ("native", "corrected", "32-temporal-direct-42-decoderunits")


def power(v):
    return v.square().mean((1, 2, 3, 4))


def wave(v):
    return v - v.mean(2, keepdim=True)


def cross(a, b):
    return (a * b).mean((1, 2, 3, 4))


@torch.inference_mode()
def predict_without_source_donors(model, prefix, age, batch, observer):
    gain = model.gain
    groups_to_exclude = [row["group"] for row in batch]
    gain.begin(prefix, WINDOW * age, model.mode, groups_to_exclude)
    templates = gain.path.strong.base.system.bg.templates
    donor_ids = gain.path.strong.donors[0].tolist()
    assert all(templates.groups[i] != banned for ids, banned in zip(donor_ids, groups_to_exclude) for i in ids)
    result = []
    for j in range(age):
        t = WINDOW * j
        h = gain.path.strong.h
        p, features = gain.predict(t, None, model.action)
        v = gain.release(t, p, features, model.cal, model.w, model.action)
        observer(t, h, v)
        result.append(v)
    return torch.cat(result, 2)


@torch.inference_mode()
def screen():
    ds = Episodes("dipred", "fit")
    cases = ds.cases(200, "fit", 42)
    out = []
    contrast_records = []
    for arm in ARMS:
        means = {}
        model = build(arm)
        for batch in groups(cases, 5):
            segment = ds.load(batch, 200)
            predictions = {}
            for age in AGES:
                start = (10 - age) * WINDOW
                prefix = segment[:, :, start:start + WINDOW].contiguous()
                history = prefix
                windows = 0

                def issued(t, h, *values):
                    nonlocal history, windows
                    assert t == WINDOW * windows and torch.equal(h, history)
                    history = values[-1]
                    windows += 1

                if arm == "corrected":
                    result = predict_without_source_donors(model, prefix, age, batch, issued)
                else:
                    result = model(prefix, age * WINDOW, observe=issued)
                assert windows == age and torch.equal(result[:, :, -WINDOW:], history)
                predictions[age] = history
            target = segment[:, :, -WINDOW:]
            actual_wave = wave(target)
            for age, pred in predictions.items():
                p = wave(pred)
                error = target - pred
                fresh_delta = wave(predictions[1] - pred)
                # Offline comparison only. The fresher prefix belongs to another rollout.
                values = dict(mse=power(error), mean_mse=power(error.mean(2, keepdim=True)),
                              wave_mse=power(wave(error)), actual_wave_power=power(actual_wave),
                              prediction_wave_power=power(p), ordered_cross=cross(p, actual_wave),
                              reversed_cross=cross(p.flip(2), actual_wave),
                              fresh_wave_delta_power=power(fresh_delta),
                              fresh_wave_delta_cross=cross(fresh_delta, wave(error)))
                field_means = torch.stack([v.mean(2) for v in
                                           (segment[:, :, (10-age)*WINDOW:(11-age)*WINDOW],
                                            target, pred)], 1).cpu()
                for row, fields in zip(batch, field_means):
                    means.setdefault((row["file"], age), []).append((row["start"] + 200, fields))
                flat = torch.stack(list(values.values()), dim=1).cpu().tolist()
                for row, v in zip(batch, flat):
                    out.append(dict(arm=arm, age=age, file=row["file"], condition=row["re"],
                                    target_start=row["start"] + 200,
                                    prefix_start=row["start"] + (10 - age) * WINDOW,
                                    **dict(zip(values, v))))
        for case in ds.rows:
            for age in AGES:
                ordered = sorted(means[case["file"], age], key=lambda pair: pair[0])
                for i, (early, first) in enumerate(ordered):
                    for late, last in ordered[i + 1:]:
                        # Use identical disjoint pairs across all five ages.
                        if late - early < 220:
                            continue
                        initial, actual, pred = (last - first).double().unbind(0)
                        contrast_records.append(dict(arm=arm, age=age, file=case["file"],
                            condition=case["re"], early=early, late=late,
                            true_power=float(actual.square().mean()), pred_power=float(pred.square().mean()),
                            init_power=float(initial.square().mean()), dot=float((actual*pred).mean()),
                            init_dot=float((actual*initial).mean()),
                            error=float((actual-pred).square().mean())))
        print("completed", arm, len(cases), "matched targets", flush=True)
    contrasts = pd.DataFrame(contrast_records)
    contrasts.to_csv(ROOT / "results/full_residual_origin_contrasts_source.csv.gz", index=False)
    summarize_contrasts(contrasts, len(ds.rows))
    return pd.DataFrame(out)


def summarize_contrasts(contrasts, file_count):
    metrics = ["true_power", "pred_power", "init_power", "dot", "init_dot", "error"]
    assert np.allclose(contrasts.error, contrasts.true_power + contrasts.pred_power - 2*contrasts["dot"])
    assert not contrasts.duplicated(["arm", "age", "file", "early", "late"]).any()
    assert contrasts.groupby(["arm", "age"]).file.nunique().eq(file_count).all()
    per_re = contrasts.groupby(["arm", "age", "condition", "file"])[metrics].mean().groupby(
        ["arm", "age", "condition"]).mean()
    equal = per_re.groupby(["arm", "age"]).mean().assign(condition="equal_Re").set_index(
        "condition", append=True)
    table = pd.concat([per_re, equal]).reset_index()
    table["skill_pct"] = 100 * (1 - table.error / table.true_power)
    table["corr"] = table["dot"] / np.sqrt(table.true_power * table.pred_power)
    table["prefix_corr"] = table.init_dot / np.sqrt(table.true_power * table.init_power)
    table.to_csv(ROOT / "results/full_residual_origin_contrasts_summary.csv", index=False)


def summarize(d):
    keys = ["arm", "age"]
    metrics = list(d.columns[d.columns.get_loc("mse"):])
    assert np.allclose(d.mse, d.mean_mse + d.wave_mse, rtol=3e-6)
    assert np.allclose(d.wave_mse, d.actual_wave_power + d.prediction_wave_power - 2*d.ordered_cross,
                       rtol=3e-6)
    identity = ["arm", "file", "target_start"]
    assert not d.duplicated(identity + ["age"]).any()
    assert d.groupby(identity).age.nunique().eq(len(AGES)).all()
    assert (d.target_start - d.prefix_start == WINDOW * d.age).all()
    files = d.groupby(keys + ["condition", "file"])[metrics].mean()
    per_re = files.groupby(keys + ["condition"]).mean()
    equal = per_re.groupby(keys).mean().assign(condition="equal_Re").set_index("condition", append=True)
    rows = pd.concat([per_re, equal]).reset_index()
    rows["wave_skill_pct"] = 100 * (1 - rows.wave_mse / rows.actual_wave_power)
    rows["order_vs_reverse_pct"] = 200 * (rows.ordered_cross - rows.reversed_cross) / rows.actual_wave_power
    rows["wave_correlation"] = rows.ordered_cross / np.sqrt(rows.actual_wave_power * rows.prediction_wave_power)
    rows["fresh_wave_gain_pct_of_mse"] = 100 * (
        2 * rows.fresh_wave_delta_cross - rows.fresh_wave_delta_power) / rows.mse
    rows.to_csv(ROOT / "results/full_residual_matched_age_summary.csv", index=False)
    print(rows[rows.condition == "equal_Re"][keys + ["mse", "wave_skill_pct", "wave_correlation",
               "order_vs_reverse_pct", "fresh_wave_gain_pct_of_mse"]].round(6).to_string(index=False), flush=True)


if __name__ == "__main__":
    configure("cuda")
    measurements = screen()
    measurements.to_csv(ROOT / "results/full_residual_matched_age_source.csv.gz", index=False)
    summarize(measurements)
