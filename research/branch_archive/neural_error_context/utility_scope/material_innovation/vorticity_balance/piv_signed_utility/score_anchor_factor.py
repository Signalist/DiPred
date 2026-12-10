"""Measure paired anchor-coordinate effects in all four training conditions."""
import pandas as pd

from acquire_poitiers import sha_file, write
from fit_matched_anchor_coordinates import OUT as FIT, ROOT
from fit_signed_state import BASE
from run_innovations import read_json
from score_coverage import compare
from score_external import METRICS
from score_grouped import grouped_bounds

OUT = ROOT / "anchor_score"
PAIR = (("matched_both", "cross_cross"), ("matched_target", "cross_cross"), ("matched_query", "cross_cross"),
        ("matched_both", "matched_query"), ("matched_both", "matched_target"),
        *((a, BASE) for a in ("cross_cross", "matched_both", "matched_query", "matched_target")))


def main():
    OUT.mkdir(exist_ok=True)
    p = FIT / "physical_leads.csv.gz"
    receipt = FIT / "receipt.json"
    assert read_json(receipt)["products"][p.name] == sha_file(p)
    raw = pd.read_csv(p)
    parts = []
    for step in sorted(raw[raw.checkpoint.gt(0)].checkpoint.unique()):
        f = raw[raw.checkpoint.isin((step, 0))]
        c = f[(f.rate.eq(1) & f.lead.mod(2).eq(0)) | (f.rate.eq(2) & f.lead.le(10))]
        for tag, rows, axes in (("full", f, METRICS), ("common", c, ("mse",))):
            keys = ["panel", "domain", "group", "file", "clock", "label"]
            averages = rows.assign(clock=rows.rate, label=rows.arm).groupby(keys, as_index=False)[list(axes)].mean()
            for panel, part in averages.groupby("panel"):
                for metric in axes:
                    for arm, ref in PAIR:
                        ci, n = grouped_bounds(part, metric, arm, ref)
                        for row in compare(part, metric, arm, ref):
                            if row["domain"] == "macro":
                                continue
                            j = row["rate"]
                            parts.append(dict(panel=panel, checkpoint=int(step), view=tag, arm=arm, reference=ref,
                                 metric=metric, groups=n, group_lo=ci[0,j], group_hi=ci[1,j], **row))
    summary = pd.DataFrame(parts)
    path = OUT / "paired.csv"
    summary.to_csv(path, index=False)
    write(OUT / "receipt.json", dict(code=sha_file(__file__), readout=sha_file(receipt), new_native_denoises=0,
          products={path.name: sha_file(path)}))
    print(summary.query("view=='full' & rate==0 & metric=='mse'")[["panel","checkpoint","arm","reference",
          "effect_pct","group_lo","group_hi","candidate_mse","reference_mse"]].round(6).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
