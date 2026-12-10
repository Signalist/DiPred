"""Match measured correction utility by distance from the edge and streamwise position."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from fit_dynamic import setup
from fit_phase import GZIP, save
from stage_refinement_fields import filestamp
from support_utility import ARMS, SEEDS, known_predictions, past_fields, regions, truths


HERE = Path(__file__).resolve().parent
OUT = HERE / "matched_geometry"
COMPARISONS = ("past_missing", "near_missing")
METRICS = ("base", "mse", "net")


def strata(height, width):
    y, x = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    depth = torch.stack((x, width - 1 - x, y, height - 1 - y)).amin(0)
    labels = (width + 7) // 8 * depth + x.div(8, rounding_mode="floor")
    return [(int(label), labels == label) for label in labels.unique() if label // ((width + 7) // 8) >= 2]


def proxy_groups(field):
    x = field["observed"][:, :, -5:]
    motion = x.diff(dim=2).square().mean((1, 2))
    disagreement = (field["native"] - field["anchor"]).square().mean((1, 2))

    def values(v):
        table = v[:, 2:-2, 2:-2].flatten(1)
        limits = torch.quantile(table, v.new_tensor([1 / 3, 2 / 3]), dim=1).T
        return (v[:, None] >= limits[:, :, None, None]).sum(1)

    return 3 * values(motion) + values(disagreement)


def match(regional, valid, proxies=None):
    for label, band in strata(*valid.shape[-2:]):
        bands = [(label, band)] if proxies is None else [(9 * label + k, ((proxies == k) & band)[:, None])
                                                         for k in range(9)]
        for key, layer in bands:
            reference = valid & regional["fully_observed"][:, None] & layer
            for group in COMPARISONS:
                affected = valid & regional[group][:, None] & layer
                sizes = [x.sum((2, 3)) for x in (affected, reference)]
                n = torch.minimum(*sizes)
                if n.any():
                    yield key, group, affected, reference, sizes, n


def rows(meta, fields, matching, seed, arm):
    out = []
    for label, group, affected, reference, (a_size, b_size), matched in matching:
        pi, lead = torch.nonzero(matched, as_tuple=True)
        rec = meta.iloc[pi.tolist()][["file", "group", "origin"]].reset_index(drop=True)
        rec = rec.assign(stratum=label, lead=lead + 1, seed=seed, arm=arm, group1=group,
                         group1_N=a_size[pi, lead], reference_N=b_size[pi, lead], weight=matched[pi, lead])
        for role, mask, size in (("group1", affected, a_size), ("reference", reference, b_size)):
            for metric, field in fields.items():
                values = (field * mask).sum((2, 3), dtype=torch.float64)
                rec[f"{role}_{metric}"] = (values[pi, lead] / size[pi, lead]).numpy()
        out.append(rec)
    return pd.concat(out, ignore_index=True)


def summarize(data, all_files):
    metrics = [f"{group}_{metric}" for group in ("group1", "reference") for metric in METRICS]
    base = data[["group", "file", "origin", "lead", "group1", "seed", "arm", "weight"]].copy()
    base[metrics] = data[metrics].mul(data.weight, axis=0)
    fields = base.groupby(["file", "group1", "seed", "arm"], as_index=False)[["weight", *metrics]].sum()
    fields[metrics] = fields[metrics].div(fields.weight, axis=0)
    assert np.allclose(fields.group1_base - fields.group1_mse, fields.group1_net, atol=1e-9)
    assert np.allclose(fields.reference_base - fields.reference_mse, fields.reference_net, atol=1e-9)
    by_file = fields.groupby(["file", "group1", "arm"], as_index=False)[["weight", *metrics]].mean()
    selection = []
    for (group, arm), p in by_file.groupby(["group1", "arm"]):
        assert len(p) >= 2
        A = p[metrics].to_numpy()
        samples = A[np.random.default_rng(42).integers(0, len(A), size=(9999, len(A)))].mean(1)
        a = A.mean(0)

        def percent(v):
            return 100 * (v[..., 2] / v[..., 0] - v[..., 5] / v[..., 3])

        diff = percent(a)
        lo, hi = np.quantile(percent(samples), [0.025, 0.975])
        absent = ';'.join(sorted(set(all_files) - set(p.file)))
        selection.append(dict(arm=arm, group1=group, n_files=len(A), unmatched_files=absent,
                              mean_matched_weight=p.weight.mean(),
                              affected_mse=a[1], reference_mse=a[4], affected_base=a[0], reference_base=a[3],
                              affected_gain_pct=100 * a[2] / a[0], reference_gain_pct=100 * a[5] / a[3],
                              absolute_net_gap=a[2] - a[5], gap_pp=diff, file_lo_pp=lo, file_hi_pp=hi))
    return by_file, pd.DataFrame(selection)


def run():
    setup()
    torch.set_num_threads(4)
    raw, ref, mask, note, reference_note = past_fields()
    prediction, issued = known_predictions()
    target, target_hash = truths()
    base = ref["anchor"] / ref["velocity_ratio"]
    fixed = (target["y"] - base).square().mean(1)
    meta = pd.DataFrame(raw["rows"])
    regional, proxies = regions(mask), proxy_groups(ref)
    all_rows, all_files, all_gains = [], [], []
    for name, proxy in (("geometry", None), ("geometry_and_difficulty", proxies)):
        pairs = list(match(regional, target["mask"], proxy))
        results = []
        for seed in SEEDS:
            for arm in ARMS:
                mse = (target["y"] - prediction[seed, arm]).square().mean(1)
                results.append(rows(meta, {"base": fixed, "mse": mse, "net": fixed-mse}, pairs, seed, arm))
        combined = pd.concat(results, ignore_index=True)
        files, gains = summarize(combined, meta.file.unique())
        all_rows.append(combined.assign(matching=name))
        all_files.append(files.assign(matching=name))
        all_gains.append(gains.assign(matching=name))
    data, by_file, gains = [pd.concat(x, ignore_index=True) for x in (all_rows, all_files, all_gains)]
    OUT.mkdir(exist_ok=True)
    data.to_csv(OUT / "matched_strata.csv.gz", index=False, compression=GZIP)
    by_file.to_csv(OUT / "per_file.csv", index=False)
    gains.to_csv(OUT / "summary.csv", index=False)
    save(OUT, code=filestamp(__file__), protocol=filestamp(HERE / "GEOMETRY_PROTOCOL.md"),
         mask=note["masks_sha256"], frozen=reference_note["sha256"], issued=issued["issued"],
         targets=target_hash, windows=len(base), new_native_denoises=0, new_confirmation_opened=0)
    print(gains.to_string(index=False))


if __name__ == "__main__":
    run()
