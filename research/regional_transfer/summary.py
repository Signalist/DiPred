"""File-equal scores, paired intervals and residual diagnostics with signed queries retained."""

import json
import numpy as np
import pandas as pd
from data import OUT, ROLES
from queries import NAMES

METRICS = [
    "crps",
    "pin05",
    "pin50",
    "pin95",
    "width",
    "cover",
    "lower",
    "upper",
    "sd",
    "bias",
    "z",
    "abs_error",
    "z2",
    "squared_error",
]


def bootstrap(g, base, alt):
    x, y = g[alt].values, g[base].values
    i = np.random.default_rng(2026).integers(len(g), size=(5000, len(g)))
    lo, hi = np.quantile(100 * (1 - x[i].mean(1) / y[i].mean(1)), [0.025, 0.975])
    return dict(
        arm=alt,
        ref=base,
        gain=100 * (1 - x.mean() / y.mean()),
        absolute=y.mean() - x.mean(),
        lo=lo,
        hi=hi,
        wins=int((x < y).sum()),
        files=len(g),
    )


def summarize():
    files = []
    pairs = []
    corr = []
    calibration = []
    for role in ["inside", "calibration", *ROLES]:
        d = pd.read_csv(OUT / f"gaussian-{role}.csv.gz")
        d["members"] = 0
        if role in ROLES:
            mc = pd.read_csv(OUT / f"members-{role}.csv.gz")
            d = pd.concat([d, mc], ignore_index=True)
        d["abs_error"] = d.bias.abs()
        d["z2"] = d.z**2
        d["squared_error"] = d.bias**2
        keys = ["split", "file", "re", "arm", "members", "channel", "query"]
        g = d.groupby(keys, sort=False)
        v = g[METRICS].mean()
        v[["z05", "z50", "z95"]] = (
            g.z.quantile([0.05, 0.50, 0.95])
            .unstack()
            .rename(columns={0.05: "z05", 0.5: "z50", 0.95: "z95"})
        )
        file = v.reset_index()
        primary = (
            file[file["query"].isin(NAMES[:6])]
            .groupby(keys[:-1], as_index=False)[METRICS]
            .mean()
            .assign(query="six_means")
        )
        f = pd.concat([file, primary], ignore_index=True)
        files.append(f)
        # Record relation of magnitude to spread at query and case level; file remains unit for summaries.
        for (arm, c, q), a in d[
            (d.members == 0)
            & d.arm.isin(
                [
                    "M0_sep",
                    "M1_translation",
                    "base_scale_held",
                    "M3_separable",
                    "M3_joint",
                    "M3_six",
                ]
            )
        ].groupby(["arm", "channel", "query"]):
            ranks = a.groupby("file")[["sd", "abs_error"]].rank()
            per = ranks.groupby(a.file).apply(lambda r: r.sd.corr(r.abs_error))
            t1 = a.groupby("file")[["sd", "abs_error"]].mean()
            calibration.append(
                dict(
                    split=role,
                    arm=arm,
                    channel=c,
                    query=q,
                    within_file_spearman=per.mean(),
                    between_file_spearman=t1.sd.rank().corr(t1.abs_error.rank()),
                )
            )
        for (c, query), a in f[f.members == 0].groupby(["channel", "query"]):
            mat = a.pivot(index="file", columns="arm", values="crps")
            for alt, refs in [
                (
                    "M3_joint",
                    ["M3_independent", "M3_separable", "M3_six", "M3_shared", "M3_loo"],
                ),
                (
                    "M3_separable",
                    [
                        "M3_independent",
                        "M3_six",
                        "M3_shared",
                        "M3_loo",
                        "M0_sep",
                        "original_separable",
                    ],
                ),
                (
                    "legacy_joint",
                    ["legacy_separable", "legacy_six", "legacy_independent"],
                ),
                ("M3_six", ["M3_task", "M3_shared"]),
                ("M1_translation", ["M0_sep"]),
                ("base_scale_held", ["M0_sep"]),
                ("base_corr_held", ["M0_sep"]),
            ]:
                for ref in refs:
                    if ref in mat and alt in mat:
                        pairs.append(
                            dict(
                                split=role,
                                channel=c,
                                query=query,
                                **bootstrap(mat, ref, alt),
                            )
                        )
        for (arm, c), a in d[
            (d.members == 0)
            & d.arm.isin(
                ["M3_independent", "M3_separable", "M3_joint", "M3_six", "M3_task"]
            )
        ].groupby(["arm", "channel"]):
            sel = a.pivot(
                index=["file", "origin", "re"], columns="query", values=["bias", "sd"]
            )
            for query, i, j in [(NAMES[8], 5, 1), (NAMES[9], 3, 2)]:
                x, y = sel.sd[NAMES[i]], sel.sd[NAMES[j]]
                z1, z2 = sel.bias[NAMES[i]] / x, sel.bias[NAMES[j]] / y
                vals = pd.DataFrame(
                    dict(
                        predicted=(x * x + y * y - sel.sd[query] ** 2) / (2 * x * y),
                        zprod=z1 * z2,
                        z1=z1,
                        z2=z2,
                        z1sq=z1 * z1,
                        z2sq=z2 * z2,
                    )
                ).reset_index()
                corr.append(
                    vals.groupby(["file", "re"], as_index=False)
                    .mean()
                    .assign(split=role, arm=arm, channel=c, query=query)
                )
    f = pd.concat(files)
    f.to_csv(OUT / "files.csv.gz", index=False, float_format="%.10g")
    scores = f.groupby(["split", "arm", "members", "channel", "query"])[METRICS].mean()
    scores.to_csv(OUT / "scores.csv.gz", float_format="%.10g")
    f.groupby(["split", "re", "arm", "members", "channel", "query"])[
        METRICS
    ].mean().to_csv(OUT / "regimes.csv.gz", float_format="%.10g")
    pd.concat(corr).to_csv(OUT / "contrast-correlations.csv.gz", index=False)
    pd.DataFrame(calibration).to_csv(OUT / "scale-error-relation.csv", index=False)
    pd.DataFrame(pairs).to_csv(OUT / "paired.csv.gz", index=False)
    print(
        scores.reset_index()
        .query("members==0 and channel=='u' and query=='six_means'")
        .pivot(index="arm", columns="split", values="crps")
        .mul(1000)
        .round(3)
        .to_string()
    )


def point():
    p = pd.read_csv(OUT / "point-windows.csv.gz")
    p["model"] = p.base + "_" + p.arm
    out = []
    pairs = []
    for phase, mask in [
        ("all", p.lead >= 1),
        ("first", p.lead == 1),
        ("late", p.lead >= 16),
    ]:
        f = (
            p[mask]
            .groupby(["split", "re", "file", "model"])[["mse", "mean", "dynamic"]]
            .mean()
            .reset_index()
            .assign(segment=phase)
        )
        out.append(f)
        for role, g in f.groupby("split"):
            mat = g.pivot(index="file", columns="model", values="mse")
            for alt in ["simple_difference", "strong_difference"]:
                for ref in [
                    "simple_base",
                    "strong_base",
                    "linear_base",
                    alt.replace("difference", "unrestricted"),
                ]:
                    pairs.append(
                        dict(split=role, segment=phase, **bootstrap(mat, ref, alt))
                    )
    f = pd.concat(out)
    f.to_csv(OUT / "point-files.csv", index=False)
    pd.DataFrame(pairs).to_csv(OUT / "point-paired.csv", index=False)
    print(
        f.query("segment=='all'")
        .groupby(["model", "split"])
        .mse.mean()
        .unstack()
        .mul(1e6)
        .round(3)
        .to_string()
    )


if __name__ == "__main__":
    summarize()
    point()
