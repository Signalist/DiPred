"""Score the nested amplitude experiment without pooling windows as independent samples."""
import pandas as pd

from acquire_poitiers import sha_file, write
from nested_amplitude import OUT as FIT, ROOT
from run_innovations import read_json
from score_coverage import compare
from score_external import METRICS
from score_grouped import grouped_bounds
from score_roughness import KEYS, legacy, raw

OUT = ROOT / "amplitude_score"
PRIMARY = "aligned_calibrated"
COMPARISONS = (
    (PRIMARY, "aligned_unchanged"), (PRIMARY, "aligned_base"), (PRIMARY, "shifted_calibrated"),
    (PRIMARY, "history_query_calibrated"), (PRIMARY, "strict_history_calibrated"), (PRIMARY, "strict_history_base"),
    ("shifted_calibrated", "shifted_base"), ("history_query_calibrated", "history_query_base"),
    ("strict_history_calibrated", "strict_history_base"),
)
REFERENCES = ("native", "simple_refit", "strong_direct", "ordinary_ridge", "ordinary_logit",
              "strong_state_history", "released_full")


def scores(q):
    stats = []
    views = (("full", q, METRICS), ("common", q[(q.rate.eq(1) & q.lead.mod(2).eq(0)) |
                                                (q.rate.eq(2) & q.lead.le(10))], ("mse",)))
    for scope, data, metrics in views:
        for (unit, step), g in data.groupby(["modality", "checkpoint"]):
            f = g.assign(clock=g.rate).groupby(["domain", "group", "file", "clock", "label"])[list(metrics)].mean().reset_index()
            for arm, ref in (*COMPARISONS, *((PRIMARY, k) for k in REFERENCES)):
                for m in metrics:
                    interval, num = grouped_bounds(f, m, arm, ref)
                    for row in compare(f, m, arm, ref):
                        if row["domain"] == "macro":
                            continue
                        j = row["rate"]
                        stats.append(dict(modality=unit, checkpoint=step, view=scope, metric=m, arm=arm,
                                          reference=ref, groups=num, group_lo=interval[0, j], group_hi=interval[1, j], **row))
    return pd.DataFrame(stats)


def main():
    OUT.mkdir(exist_ok=True)
    check = read_json(FIT / "receipt.json")
    path = FIT / "physical_leads.csv.gz"
    assert check["products"][path.name] == sha_file(path)
    q = pd.read_csv(path)
    hold_key = KEYS + ["arm", "checkpoint", "variant"]
    assert q.groupby(hold_key).calibration.nunique().eq(2).all()
    assert not q.duplicated(hold_key + ["calibration"]).any()
    ordinary = raw(42, "physical_leads.csv.gz")
    published, trace = legacy(ordinary)
    existing = ordinary[ordinary.arm.isin(REFERENCES)].copy()
    fixed = pd.concat((existing, published), ignore_index=True).rename(columns={"arm": "label"})
    hold = q.assign(label=q.arm + "_" + q.variant)
    fixed_steps = [fixed.assign(checkpoint=int(c)) for c in sorted(hold.checkpoint.unique())]
    result = scores(pd.concat((hold, *fixed_steps), ignore_index=True))
    result.to_csv(OUT / "paired.csv", index=False)
    write(OUT / "receipt.json", dict(model=sha_file(FIT / "receipt.json"), legacy=trace, code=sha_file(__file__),
          rows=len(result), new_native_denoises=0, products={"paired.csv": sha_file(OUT / "paired.csv")}))
    print(result.query("view=='full' & rate==0 & metric=='mse'")[["modality", "checkpoint", "arm", "reference",
          "effect_pct", "group_lo", "group_hi", "candidate_mse", "reference_mse"]].round(7).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
