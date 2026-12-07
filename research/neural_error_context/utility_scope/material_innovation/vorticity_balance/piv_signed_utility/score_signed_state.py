"""Score full windows, shared physical times and energy of the free signed state."""
import argparse

import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file, write
from analyze_alignment import render
from fit_signed_state import BASE, OUT as FIT, PURE, ROOT, STEPS
from run_innovations import read_json
from score_coverage import compare
from score_external import METRICS
from score_grouped import grouped_bounds
from signed_state_model import ARMS

OUT = ROOT / "state_score"
COMMON = ("native", "simple_refit", "strong_direct", "ordinary_ridge", "ordinary_logit",
          "full", "strict_full", "strong_state_history", "empirical", "persistence", BASE, PURE)
PAIRS = [(a, PURE if a == "zero_native" else BASE) for a in ARMS]
PAIRS += [("signed", r) for r in (*ARMS[1:], *COMMON) if r != BASE]
PAIRS.append((BASE, PURE))
DISPLAY = {BASE: "Frozen measured mean", PURE: "Frozen strict mean", "signed": "Signed memory",
           "parallel": "Signed parallel", "magnitude": "Magnitude memory", "ordinary_ridge": "Ordinary ridge",
           "zero_native": "Strict history memory", "native": "Native DiPred", "simple_refit": "SimpleRes"}


def exact(score, terms):
    keys = ["panel", "file", "boundary", "rate", "lead", "checkpoint", "arm", "seed"]
    physical = score[score.checkpoint.gt(0)].set_index(keys).mse
    t = terms.set_index(keys)
    after = (t.anchor_mse - t.twice_dot + t.energy).rename("decomposed")
    p = after.to_frame().join(physical, how="outer", validate="one_to_one")
    assert not p.isna().any().any()
    gap = (p.decomposed - p.mse).abs()
    assert gap.max() < 1e-8
    return float(gap.max())


def relative(frame, seed):
    out = []
    for step in STEPS:
        q = frame[frame.checkpoint.isin((0, step))]
        common = q[(q.rate.eq(1) & q.lead.mod(2).eq(0)) | (q.rate.eq(2) & q.lead.le(10))]
        for mode, values, targets in (("full", q, METRICS), ("common", common, ("mse",))):
            info = ["panel", "domain", "file", "group", "clock", "label"]
            ag = values.assign(clock=values.rate, label=values.arm).groupby(info, as_index=False)[list(targets)].mean()
            for tag, f in ag.groupby("panel"):
                present = set(f.label)
                for a, b in PAIRS:
                    if not {a, b}.issubset(present):
                        continue
                    for m in targets:
                        ci, groups = grouped_bounds(f, m, a, b)
                        for r in compare(f, m, a, b):
                            if r["domain"] != "macro":
                                j = r["rate"]
                                out.append(dict(seed_set=seed, panel=tag, checkpoint=step, view=mode, metric=m,
                                    arm=a, reference=b, groups=groups, group_lo=ci[0, j], group_hi=ci[1, j], **r))
    return out


def signed(terms):
    output = []
    for tag, v in (("full", terms), ("first", terms[terms.lead.eq(1)]),
                   ("early5", terms[terms.lead.le(5)]), ("late5", terms[terms.lead.ge(16)])):
        ks = ["panel", "arm", "checkpoint", "rate", "file"]
        t = v.groupby(ks)[["anchor_mse", "twice_dot", "energy"]].mean().groupby(level=ks[:-1]).mean()
        u = t.assign(align_pct=100*t.twice_dot/t.anchor_mse, energy_pct=100*t.energy/t.anchor_mse).reset_index()
        aggregate = u.groupby(["panel", "arm", "checkpoint"]).mean(numeric_only=True).reset_index().assign(rate=0)
        output.append(pd.concat((u, aggregate), ignore_index=True).assign(view=tag))
    return pd.concat(output, ignore_index=True)


def main(seeds):
    dest = OUT / ("_".join(str(k) for k in seeds))
    dest.mkdir(exist_ok=True, parents=True)
    references, raw, moments, rows = {}, [], [], []
    for k in seeds:
        directory = FIT / str(k)
        receipt = directory / "receipt.json"
        n = read_json(receipt)
        for name, val in n["products"].items():
            assert sha_file(directory / name) == val
        raw.append(pd.read_csv(directory / "physical_leads.csv.gz"))
        moments.append(pd.read_csv(directory / "signed_leads.csv.gz"))
        references[str(k)] = sha_file(receipt)
        rows.extend(relative(raw[-1], str(k)))
    all_ = pd.concat(raw, ignore_index=True)
    terms = pd.concat(moments, ignore_index=True)
    gap = exact(all_, terms)
    if len(seeds) > 1:
        assert all_.groupby(["panel", "file", "boundary", "arm", "rate", "lead", "checkpoint"]).seed.nunique().eq(len(seeds)).all()
        rows.extend(relative(all_, "all"))
    score = pd.DataFrame(rows)
    score.to_csv(dest / "paired.csv", index=False)
    signed(terms).to_csv(dest / "signed_summary.csv", index=False)
    curves = []
    for (tag, rate), q in all_[all_.checkpoint.isin((0, STEPS[-1]))].groupby(["panel", "rate"]):
        charts = {k: value for k, value in DISPLAY.items() if k in set(q.arm)}
        t = q[q.arm.isin(charts)].groupby(["file", "arm", "lead"]).mse.mean().groupby(level=["arm", "lead"]).mean().unstack("arm")
        assert list(t.index) == list(range(1, 21))
        render(t, charts, dest / f"{tag}_rate{rate}")
        curves.append(t.reset_index().assign(panel=tag, rate=rate))
    plots = list(dest.glob("*.png"))
    assert len(plots) == 8 and all(Image.open(p).size == (1500, 600) for p in plots)
    pd.concat(curves, ignore_index=True).to_csv(dest / "curves.csv", index=False)
    write(dest / "receipt.json", dict(code=sha_file(__file__), runs=references, max_mse_decomposition_error=gap,
          rows=len(score), new_native_denoises=0, products={p.name: sha_file(p) for p in dest.iterdir() if p.name != "receipt.json"}))
    fields = ["panel", "checkpoint", "arm", "reference", "effect_pct", "group_lo", "group_hi", "candidate_mse", "reference_mse"]
    print(score.query("arm in ['signed','measured_mean'] & rate==0 & view=='full' & metric=='mse'")[fields]
          .round(7).to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    main(parser.parse_args().seeds)
