"""Compare physical forecasts on the same original files and complete horizons."""

from pathlib import Path

import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file, write
from analyze_alignment import render
from score_components import views
from score_coverage import compare
from score_grouped import grouped_bounds


def fit_scores(data, pairs, steps):
    output = []
    for scope, panel in data.groupby("scope"):
        for label, actual, measures in views(panel):
            for step in steps:
                active = actual[actual.checkpoint.isin((0, step))]
                grouped = active.assign(clock=active.rate, label=active.arm).groupby(
                    ["domain", "group", "file", "clock", "label"], as_index=False
                )[list(measures)].mean()
                available = set(grouped.label)
                for a, b in pairs:
                    if not {a, b} <= available:
                        continue
                    for metric in measures:
                        bounds, count = grouped_bounds(grouped, metric, a, b)
                        for row in compare(grouped, metric, a, b):
                            if row["domain"] != "macro":
                                rate = row["rate"]
                                output.append(dict(scope=scope, view=label, checkpoint=step, arm=a, reference=b,
                                                   metric=metric, groups=count, group_lo=bounds[0, rate],
                                                   group_hi=bounds[1, rate], **row))
    return pd.DataFrame(output)


def scoreboard(out, data, pairs, labels, steps, metadata):
    out.mkdir(parents=True, exist_ok=True)
    table = fit_scores(data, pairs, steps)
    table.to_csv(out / "paired.csv", index=False)
    active = data[data.arm.isin(labels) & data.checkpoint.isin((0, steps[-1]))]
    plotted = []
    for (scope, rate), panel in active.groupby(["scope", "rate"]):
        lead = panel.groupby(["file", "arm", "lead"]).mse.mean()
        points = lead.groupby(level=["arm", "lead"]).mean().unstack("arm")
        assert points.index.tolist() == list(range(1, 21))
        render(points, {k: v for k, v in labels.items() if k in points}, out / f"{scope}_{rate}")
        plotted.append(points.reset_index().assign(scope=scope, rate=rate))
    pd.concat(plotted, ignore_index=True).to_csv(out / "curves.csv", index=False)
    pictures = sorted(out.glob("*.png"))
    assert len(pictures) == 16 and all(Image.open(f).size == (1500, 600) for f in pictures)
    report = pd.concat(plotted).drop(columns="lead").groupby(["scope", "rate"], as_index=False).mean()
    report.to_csv(out / "absolute_mse.csv", index=False)
    items = (*pictures, out / "paired.csv", out / "curves.csv", out / "absolute_mse.csv")
    write(out / "receipt.json", dict(scores_code=sha_file(Path(__file__)), steps=list(steps),
          new_native_denoises=0, new_confirmation_opened=0, products={f.name: sha_file(f) for f in items}, **metadata))
    return table


def primary(table, candidate):
    q = table.query("view=='full' & metric=='mse' & rate==0").query("arm == @candidate")
    print(q[["scope", "checkpoint", "reference", "effect_pct", "file_lo", "file_hi", "group_lo", "group_hi"]]
          .round(6).to_string(index=False), flush=True)
