"""Produce paired risks and signed effect decomposition over fixed trajectories."""
import argparse

import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file, write
from analyze_alignment import render
from fit_roughness import OUT as FIT, ROOT, STEPS
from roughness_model import ARMS
from run_innovations import read_json
from score_coverage import compare
from score_external import METRICS
from score_grouped import grouped_bounds

OUT = ROOT / "score"
LEGACY = ROOT.parent / "cross_cadence_state/score"
KEYS = ["modality", "file", "group", "boundary", "rate", "lead"]
PAIRS = (("aligned", "shifted"), ("aligned", "global"), ("aligned", "history_query"),
         ("aligned", "strict_history"))
COMPETITORS = ("anchor", "zero_anchor", "native", "simple_refit", "strong_direct", "ordinary_logit",
               "ordinary_ridge", "strong_state_history", "empirical", "fforma6", "released_full", "persistence", "past_mean")
CHART = dict(native="Native DiPred", simple_refit="SimpleRes", ordinary_ridge="Ordinary ridge",
             anchor="Frozen strong point", aligned="Local high-band", global_="Global high-band",
             shifted="Displaced high-band", strict_history="Strict history readout")
CHART["global"] = CHART.pop("global_")


def raw(seed, fname):
    path = FIT / str(seed)
    rec = read_json(path / "receipt.json")
    f = path / fname
    assert sha_file(f) == rec["products"][fname]
    return pd.read_csv(f)


def legacy(source):
    proof = read_json(LEGACY / "receipt.json")
    paths = LEGACY / "physical_leads.csv.gz"
    assert sha_file(paths) == proof["products"][paths.name]
    old = pd.read_csv(paths)
    old_avg = old.groupby(KEYS + ["arm"], as_index=False)[list(METRICS)].mean()
    known = source.query("arm=='native'").groupby(KEYS).mse.mean()
    expected = old_avg.query("arm=='native'").set_index(KEYS).mse
    merged = known.rename("issued").to_frame().join(expected.rename("archived"), how="outer", validate="one_to_one")
    gap = (merged.issued - merged.archived).abs()
    assert len(gap) == 2560 and gap.notna().all() and gap.max() < 1e-8
    refs = old_avg[old_avg.arm.eq("full")].copy()
    refs = refs.assign(arm="released_full", checkpoint=0, domain=refs.modality + "_controlled_cylinder")
    return refs, {"receipt": sha_file(LEGACY / "receipt.json"), "max_native_mse_delta": float(gap.max()), "keys": len(gap)}


def independent_groups(data, step, shared=False):
    q = data[data.checkpoint.isin((0, step))]
    if shared:
        q = q[(q.rate.eq(1) & q.lead.mod(2).eq(0)) | (q.rate.eq(2) & q.lead.le(10))]
    cols = ["modality", "domain", "file", "group", "clock", "label"]
    return q.assign(clock=q.rate, label=q.arm).groupby(cols, as_index=False)[list(METRICS)].mean()


def comparisons(q, label):
    result = []
    for step in STEPS:
        for mode, mets in (("full", METRICS), ("common", ("mse",))):
            for modality, r in independent_groups(q, step, mode == "common").groupby("modality"):
                arms = set(r.label)
                checks = (*PAIRS, *((a, c) for a in ARMS for c in COMPETITORS))
                for a, b in checks:
                    if not {a, b}.issubset(arms):
                        continue
                    for metric in mets:
                        bounds, group_count = grouped_bounds(r, metric, a, b)
                        for row in compare(r, metric, a, b):
                            if row["domain"] == "macro":
                                continue
                            i = row["rate"]
                            result.append(dict(seed_set=label, modality=modality, view=mode, checkpoint=step, metric=metric,
                                arm=a, reference=b, groups=group_count, group_lo=bounds[0, i], group_hi=bounds[1, i], **row))
    return result


def signed(s):
    arranged = []
    for scope, f in (
        ("full", s), ("first", s[s.lead.eq(1)]), ("early5", s[s.lead.le(5)]),
        ("late5", s[s.lead.ge(16)]),
        ("common", s[(s.rate.eq(1) & s.lead.mod(2).eq(0)) | (s.rate.eq(2) & s.lead.le(10))]),
    ):
        keys = ["modality", "checkpoint", "arm", "file", "rate"]
        vals = ["baseline", "twice_dot", "energy"]
        t = f.groupby(keys)[vals].mean().groupby(level=[0, 1, 2, 4]).mean()
        d = t.assign(alignment_pct=100 * t.twice_dot / t.baseline, energy_pct=100 * t.energy / t.baseline,
                     gain_pct=100 * (t.twice_dot - t.energy) / t.baseline).reset_index()
        levels = ["modality", "checkpoint", "arm"]
        agg = d.groupby(levels).mean(numeric_only=True).reset_index().assign(rate=0)
        arranged.append(pd.concat((d, agg), ignore_index=True).assign(view=scope))
    return pd.concat(arranged, ignore_index=True)


def main(seeds):
    output = OUT / ("_".join(map(str, seeds)))
    output.mkdir(exist_ok=True, parents=True)
    sources = {seed: raw(seed, "physical_leads.csv.gz") for seed in seeds}
    lead_terms = pd.concat([raw(seed, "signed_leads.csv.gz") for seed in seeds], ignore_index=True)
    expanded = pd.concat(sources.values(), ignore_index=True)
    prior, proof = legacy(expanded)
    result = []
    for seed, r in sources.items():
        result.extend(comparisons(pd.concat((r, prior), ignore_index=True), str(seed)))
    aggregate = pd.concat((expanded, prior), ignore_index=True)
    if len(seeds) > 1:
        seen = expanded.query("checkpoint>0").groupby(KEYS + ["arm", "checkpoint"]).seed.nunique()
        assert seen.eq(len(seeds)).all()
        result.extend(comparisons(aggregate, "all"))
    detailed = pd.DataFrame(result)
    detailed.to_csv(output / "paired.csv", index=False)
    signed(lead_terms).to_csv(output / "signed_summary.csv", index=False)
    figures = []
    for (unit, rate), q in aggregate.query("checkpoint==0 | checkpoint==640").groupby(["modality", "rate"]):
        show = {a: title for a, title in CHART.items() if a in set(q.arm)}
        w = q[q.arm.isin(show)].groupby(["file", "arm", "lead"]).mse.mean().groupby(level=[1, 2]).mean().unstack("arm")
        assert list(w.index) == list(range(1, 21))
        render(w, show, output / f"{unit}_rate{rate}")
        figures.append(w.reset_index().assign(modality=unit, rate=rate))
    pd.concat(figures, ignore_index=True).to_csv(output / "curves.csv", index=False)
    plots = list(output.glob("*.png"))
    assert len(plots) == 8 and all(Image.open(p).size == (1500, 600) for p in plots)
    write(output / "receipt.json", dict(code=sha_file(__file__), inputs={str(s): sha_file(FIT / str(s) / "receipt.json")
          for s in seeds}, prior=proof, rows=len(detailed), new_native_denoises=0,
          products={f.name: sha_file(f) for f in output.iterdir() if f.name != "receipt.json"}))
    show = ["seed_set", "modality", "checkpoint", "arm", "reference", "effect_pct", "group_lo", "group_hi",
            "candidate_mse", "reference_mse"]
    print(detailed.query("arm=='aligned' & view=='full' & rate==0 & metric=='mse'")[show]
          .round(7).to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    main(parser.parse_args().seeds)
