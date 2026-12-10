"""Compare matched local heads by seed, group and physical lead."""
import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file, write
from analyze_alignment import render
from audit_boundary import ROOT
from deformation_data import ROOT as PREVIOUS
from fit_grouped import OUT as PILOT, STEPS
from replicate_grouped import ARMS, OUT as REPEAT, SEEDS
from run_innovations import read_json
from score_coverage import compare
from score_external import METRICS
from score_grouped import CHART, MATCHED, grouped_bounds, table

OUT = ROOT / "repeated_score"


def scored(directory):
    p = directory / "physical_leads.csv.gz"
    assert sha_file(p) == read_json(directory / "receipt.json")["products"][p.name]
    return pd.read_csv(p)


def earlier():
    numeric = scored(PREVIOUS / "free_fit")
    numeric = numeric[numeric.arm.eq("free_field") & numeric.checkpoint.eq(640)]
    measured = scored(PREVIOUS / "measured_transfer")
    measured = measured[measured.label.isin(("free_field", "released_full_band"))].rename(columns={"label": "arm"})
    measured = measured.assign(role="measured")
    combo = pd.concat((numeric, measured), ignore_index=True)
    combo["arm"] = combo.arm.replace({"free_field": "published_free"})
    return combo.assign(checkpoint=0, fold=-1)


def comparable(raw, seed, step, references):
    q = raw if seed == "three_seed" else raw[raw.seed.eq(int(seed))]
    f = table(pd.concat((q, references), ignore_index=True), step)
    a = f[f.label.isin(ARMS)]
    b = f[f.label.eq("frozen_history")]
    keys = ["role", "file", "rate", "boundary", "lead"]
    for k in ARMS:
        current = a[a.label.eq(k)]
        assert set(map(tuple, current[keys].to_numpy())) == set(map(tuple, b[keys].to_numpy()))
    return f


def main():
    OUT.mkdir(exist_ok=True)
    pilot = scored(PILOT)
    references = pd.concat((pilot[pilot.checkpoint.eq(0)], earlier()), ignore_index=True)
    raw = pd.concat((pilot[pilot.arm.isin(ARMS)], scored(REPEAT)), ignore_index=True)
    keys = ["role", "file", "rate", "boundary", "arm", "checkpoint", "lead"]
    assert raw[raw.role.eq("measured")].groupby(keys).seed.nunique().eq(3).all()
    assert raw[~raw.role.eq("measured")].groupby(keys).seed.nunique().eq(3).all()
    assert not raw.duplicated(keys + ["seed", "fold"]).any()
    comparisons = [(a, b) for a in ARMS for b in (*MATCHED, "published_free", "strong_state_history")]
    comparisons.append(("local_native", "local_history"))
    scores, plots = [], []
    for seed in ("42", *(str(s) for s in SEEDS), "three_seed"):
        for step in STEPS:
            f = comparable(raw, seed, step, references)
            common = f[(f.rate.eq(1) & f.lead.mod(2).eq(0)) | (f.rate.eq(2) & f.lead.le(10))]
            for view, set_, metrics in (("full", f, METRICS), ("common", common, ("mse",))):
                for role, region in set_.groupby("role"):
                    groups = ["domain", "file", "group", "clock", "label"]
                    lead_average = region.assign(clock=region.rate).groupby(groups, as_index=False)[list(metrics)].mean()
                    names = set(lead_average.label)
                    for a, b in comparisons:
                        if not {a, b}.issubset(names):
                            continue
                        for metric in metrics:
                            ci, n = grouped_bounds(lead_average, metric, a, b)
                            for row in compare(lead_average, metric, a, b):
                                if row["domain"] != "macro":
                                    j = row["rate"]
                                    scores.append(dict(seed=seed, role=role, step=step, view=view, metric=metric, arm=a,
                                                       reference=b, groups=n, group_lo=ci[0, j], group_hi=ci[1, j], **row))
            if seed == "three_seed" and step == STEPS[-1]:
                labels = dict(CHART, published_free="Published free residual")
                for (role, rate), g in f[f.label.isin(labels)].groupby(["role", "rate"]):
                    chart = g.groupby(["file", "label", "lead"]).mse.mean().groupby(level=["label", "lead"]).mean().unstack("label")
                    assert chart.index.tolist() == list(range(1, 21)) and set(chart) == set(labels)
                    render(chart, labels, OUT / f"{role}_rate{rate}")
                    plots.append(chart.reset_index().assign(role=role, rate=rate))
    result = pd.DataFrame(scores)
    result.to_csv(OUT / "paired.csv", index=False)
    pd.concat(plots, ignore_index=True).to_csv(OUT / "curves.csv", index=False)
    charts = list(OUT.glob("*.png"))
    assert len(charts) == 12 and all(Image.open(p).size == (1500, 600) for p in charts)
    write(OUT / "receipt.json", dict(pilot=sha_file(PILOT / "receipt.json"), replicated=sha_file(REPEAT / "receipt.json"),
          code=sha_file(__file__), rows=len(result), new_native_denoises=0, products={
              p.name: sha_file(p) for p in OUT.iterdir() if p.name != "receipt.json"}))
    main = "view=='full' & metric=='mse' & rate==0 & arm=='local_native'"
    show = ["seed", "role", "step", "reference", "effect_pct", "group_lo", "group_hi", "candidate_mse", "reference_mse"]
    print(result.query(main).query("reference=='local_history'")[show].round(7).to_string(index=False), flush=True)
    print(result.query(main).query("seed=='three_seed' & step==640")[show].round(7).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
