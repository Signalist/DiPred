"""Compare parallel readouts by budget and seed on the same held data."""
import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file, write
from analyze_alignment import render
from fit_parallel_check import CONFIGS, OUT as FIT, SEEDS
from fit_signed_state import BASE, PURE, ROOT, STEPS
from run_innovations import read_json
from score_coverage import compare
from score_external import METRICS
from score_grouped import grouped_bounds

OUT = ROOT / "parallel_score"
PRIMARY = "parallel_signed"
COMPS = (*[k for k in CONFIGS if k != PRIMARY], BASE, PURE, "ordinary_ridge", "strong_state_history",
         "native", "strong_direct", "simple_refit", "ordinary_logit", "full", "strict_full", "empirical")
DISPLAY = {PRIMARY: "Signed parallel", BASE: "Frozen measured mean", PURE: "Frozen strict mean",
           "ordinary_ridge": "Ordinary ridge", "parallel_magnitude": "Magnitude parallel",
           "parallel_misaligned": "Displaced parallel", "parallel_zero_native": "Strict history parallel",
           "native": "Native DiPred", "simple_refit": "SimpleRes"}


def effects(frame, seed):
    out = []
    for step in STEPS:
        q = frame[frame.checkpoint.isin((step, 0))]
        common = q[(q.rate.eq(1) & q.lead.mod(2).eq(0)) | (q.rate.eq(2) & q.lead.le(10))]
        for view, use, metrics in (("full", q, METRICS), ("common", common, ("mse",))):
            columns = ["panel", "domain", "group", "file", "clock", "label"]
            f = use.assign(clock=use.rate, label=use.arm).groupby(columns, as_index=False)[list(metrics)].mean()
            for tag, z in f.groupby("panel"):
                for m in metrics:
                    for ref in COMPS:
                        interval, n = grouped_bounds(z, m, PRIMARY, ref)
                        for row in compare(z, m, PRIMARY, ref):
                            if row["domain"] == "macro":
                                continue
                            j = row["rate"]
                            out.append(dict(seed_set=seed, panel=tag, checkpoint=step, view=view, arm=PRIMARY, reference=ref,
                                metric=m, groups=n, group_lo=interval[0, j], group_hi=interval[1, j], **row))
    return out


def main():
    OUT.mkdir(exist_ok=True)
    checkpoint = FIT / "receipt.json"
    p = FIT / "physical_leads.csv.gz"
    assert read_json(checkpoint)["products"][p.name] == sha_file(p)
    q = pd.read_csv(p)
    old = q[q.checkpoint.eq(0)]
    trained = q[q.checkpoint.gt(0)]
    index = ["panel", "file", "boundary", "rate", "arm", "lead", "checkpoint"]
    assert trained.groupby(index).seed.nunique().eq(len(SEEDS)).all()
    report = []
    for seed in SEEDS:
        sub = trained[trained.seed.eq(seed)]
        report.extend(effects(pd.concat((old, sub), ignore_index=True), str(seed)))
    report.extend(effects(q, "all"))
    results = pd.DataFrame(report)
    results.to_csv(OUT / "paired.csv", index=False)
    figures = []
    for (panel, rate), g in q[q.checkpoint.isin((0, STEPS[-1]))].groupby(["panel", "rate"]):
        curves = g[g.arm.isin(DISPLAY)].groupby(["file", "arm", "lead"]).mse.mean().groupby(level=["arm", "lead"]).mean().unstack("arm")
        assert curves.index.tolist() == list(range(1, 21))
        render(curves, DISPLAY, OUT / f"{panel}_rate{rate}")
        figures.append(curves.reset_index().assign(panel=panel, rate=rate))
    plots = list(OUT.glob("*.png"))
    assert len(plots) == 8 and all(Image.open(p).size == (1500, 600) for p in plots)
    pd.concat(figures, ignore_index=True).to_csv(OUT / "curves.csv", index=False)
    write(OUT / "receipt.json", dict(code=sha_file(__file__), runs=sha_file(checkpoint), new_native_denoises=0,
          products={p.name: sha_file(p) for p in OUT.iterdir() if p.name != "receipt.json"}))
    keys = ["seed_set", "panel", "checkpoint", "reference", "effect_pct", "group_lo", "group_hi",
            "candidate_mse", "reference_mse"]
    filtered = results.query("rate==0 & view=='full' & metric=='mse'")
    print(filtered[filtered.reference.eq(BASE)][keys].round(6).to_string(index=False), flush=True)
    print(filtered.query("seed_set=='all' & checkpoint==480")[keys].round(6).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
