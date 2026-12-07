"""Compare training coverage on the same held raw windows and frozen anchors."""
import pandas as pd

from acquire_poitiers import sha_file, write
from fit_roughness import ROOT
from run_innovations import read_json
from score_roughness import comparisons, legacy, raw, signed

FIT = ROOT / "mixed"
OUT = ROOT / "mixed_score"
KEYS = ["modality", "arm", "checkpoint", "file", "boundary", "rate", "lead"]


def read(name):
    p = FIT / name
    proof = read_json(FIT / "receipt.json")
    assert sha_file(p) == proof["products"][name]
    return pd.read_csv(p)


def main():
    OUT.mkdir(exist_ok=True)
    q = read("physical_leads.csv.gz")
    s = read("signed_leads.csv.gz")
    original = raw(42, "physical_leads.csv.gz")
    prior, identity = legacy(q)
    source_keys = original[KEYS].sort_values(KEYS).reset_index(drop=True)
    keys = q[KEYS].sort_values(KEYS).reset_index(drop=True)
    assert keys.equals(source_keys)
    paired = pd.DataFrame(comparisons(pd.concat((q, prior), ignore_index=True), "mixed"))
    paired.to_csv(OUT / "paired.csv", index=False)
    terms = signed(s).assign(training="mixed")
    previous = signed(raw(42, "signed_leads.csv.gz")).assign(training="measured")
    effect = pd.concat((terms, previous), ignore_index=True)
    effect.to_csv(OUT / "signed_summary.csv", index=False)
    fields = ["alignment_pct", "energy_pct", "gain_pct"]
    dims = ["modality", "rate", "checkpoint", "arm", "view"]
    trend = effect.pivot(index=dims, columns="training", values=fields)
    assert not trend.isna().any().any()
    change = trend.xs("mixed", axis=1, level=1) - trend.xs("measured", axis=1, level=1)
    change.reset_index().to_csv(OUT / "change.csv", index=False)
    write(OUT / "receipt.json", dict(code=sha_file(__file__), fit=sha_file(FIT / "receipt.json"), archived=identity,
          new_native_denoises=0, products={p.name: sha_file(p) for p in OUT.glob("*.csv")}))
    keys = ["modality", "checkpoint", "reference", "effect_pct", "group_lo", "group_hi", "candidate_mse", "reference_mse"]
    relevant = paired.query("metric=='mse' & arm=='aligned' & rate==0 & view=='full'")
    print(relevant[relevant.reference.isin(("anchor", "shifted", "global", "history_query", "strict_history", "released_full"))]
          [keys].round(7).to_string(index=False), flush=True)
    print(effect.query("arm=='aligned' & rate==0 & view=='full'")[["modality","checkpoint","training",*fields]]
          .round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
