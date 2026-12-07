"""Score physical forecasts and keep true-future confidence oracles in a diagnostic table."""

import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file, write
from analyze_alignment import render
from excitation_data import ROOT
from fit_excitation_coverage import STEPS
from fit_orthogonal_confidence import ARMS, OUT as FIT
from regime_data import CENTER, HISTORY
from score_components import checked, views
from score_coverage import compare
from score_grouped import grouped_bounds
from score_signed_state import exact, signed


ANCHOR = "frozen_broad_field"
BASE = (CENTER, ANCHOR, HISTORY, "native", "simple_refit", "strong_direct", "ordinary_ridge", "empirical", "source_rate_gain")
ORACLES = ("oracle_window", "oracle_block")
NAMES = {
    "native": "Native DiPred",
    CENTER: "Released strongest forecast",
    ANCHOR: "Frozen broad direct forecast",
    "amplitude_only": "Learned confidence",
    "orthogonal_power": "Independent increment with power support",
    "orthogonal_signed": "Independent increment with signed support",
}


def comparisons(data, pairs):
    rows = []
    for scope, panel in data.groupby("scope"):
        for view, samples, metrics in views(panel):
            for step in STEPS:
                active = samples[samples.checkpoint.isin((0, step))]
                grouped = active.assign(clock=active.rate, label=active.arm).groupby(
                    ["domain", "group", "file", "clock", "label"], as_index=False
                )[list(metrics)].mean()
                available = set(grouped.label)
                for arm, reference in pairs:
                    if {arm, reference} <= available:
                        for metric in metrics:
                            bounds, count = grouped_bounds(grouped, metric, arm, reference)
                            for result in compare(grouped, metric, arm, reference):
                                if result["domain"] != "macro":
                                    rate = result["rate"]
                                    rows.append(dict(scope=scope, view=view, checkpoint=step, arm=arm,
                                                     reference=reference, metric=metric, groups=count,
                                                     group_lo=bounds[0, rate], group_hi=bounds[1, rate], **result))
    return pd.DataFrame(rows)


def main():
    fit = FIT / "42"
    data = checked(fit, "physical_leads.csv.gz")
    terms = checked(fit, "signed_leads.csv.gz")
    decomposition = exact(data, terms)
    out = ROOT / "orthogonal_score" / "42"
    out.mkdir(parents=True, exist_ok=True)
    pairs = [(a, b) for a in ARMS for b in BASE]
    pairs.extend(("orthogonal_signed", b) for b in ARMS if b != "orthogonal_signed")
    pairs.extend((a, CENTER) for a in (ANCHOR, "source_rate_gain"))
    table = comparisons(data, pairs)
    table.to_csv(out / "paired.csv", index=False)
    comparisons(data, [(a, b) for a in ORACLES for b in (CENTER, ANCHOR)]).to_csv(
        out / "truth_only_diagnosis.csv", index=False
    )
    pd.concat([signed(p).assign(scope=s) for s, p in terms.groupby("scope")]).to_csv(
        out / "signed_summary.csv", index=False
    )
    current = data[data.arm.isin(NAMES) & data.checkpoint.isin((0, STEPS[-1]))]
    curves = []
    for (scope, rate), panel in current.groupby(["scope", "rate"]):
        forecast = panel.groupby(["file", "arm", "lead"]).mse.mean().groupby(
            level=["arm", "lead"]
        ).mean().unstack("arm")
        assert forecast.index.tolist() == list(range(1, 21))
        render(forecast, {k: v for k, v in NAMES.items() if k in forecast}, out / f"{scope}_{rate}")
        curves.append(forecast.reset_index().assign(scope=scope, rate=rate))
    pd.concat(curves, ignore_index=True).to_csv(out / "curves.csv", index=False)
    imgs = list(out.glob("*.png"))
    assert len(imgs) == 16 and all(Image.open(f).size == (1500, 600) for f in imgs)
    write(out / "receipt.json", dict(code=sha_file(__file__), fit=sha_file(fit / "receipt.json"),
                                    decomposition=decomposition, new_native_denoises=0, new_confirmation_opened=0,
                                    products={f.name: sha_file(f) for f in out.iterdir() if f.name != "receipt.json"}))
    full = table.query("rate==0 & view=='full' & metric=='mse' & checkpoint==480")
    columns = ["scope", "arm", "reference", "effect_pct", "file_lo", "file_hi"]
    print(full[full.reference.isin((ANCHOR, CENTER, "amplitude_only", "orthogonal_power"))][columns]
          .round(6).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
