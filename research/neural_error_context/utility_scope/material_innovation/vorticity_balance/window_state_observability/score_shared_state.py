"""Score physical state predictions and the separate held support-segment diagnostic."""

from pathlib import Path

import pandas as pd

from acquire_poitiers import sha_file, write
from fit_shared_state import ARMS, OUT
from fit_temporal_coverage import OUT as TEMPORAL
from regime_data import CENTER, HISTORY
from run_innovations import read_json
from score_components import checked
from score_coverage import compare
from score_grouped import grouped_bounds
from score_orthogonal_confidence import comparisons
from score_views import save

ROOT = Path(__file__).resolve().parent
REFERENCES = ("native", "simple_refit", "strong_direct", "empirical", "fforma6", CENTER, HISTORY,
              "expanded_blank", "expanded_source_two", "source_history")


def support_scores():
    note = ROOT / "probe_receipt.json"
    file = ROOT / "observed_only.csv.gz"
    assert read_json(note)["products"][file.name] == sha_file(file)
    data = pd.read_csv(file)
    data = data.assign(domain="numerical", clock=data.rate, label=data.arm)
    output = []
    for (scope, mode), frame in data.groupby(["scope", "mode"]):
        grouped = frame.groupby(["domain", "group", "file", "clock", "label"], as_index=False).mse.mean()
        for arm, reference in (("neighbors", "local"), ("global", "local"), ("neighbors", "persistence"),
                               ("global", "persistence"), ("global", "zero")):
            bounds, count = grouped_bounds(grouped, "mse", arm, reference)
            for r in compare(grouped, "mse", arm, reference):
                rate = r["rate"]
                if r["domain"] != "macro":
                    output.append(dict(r, scope=scope, mode=mode, arm=arm, reference=reference, groups=count,
                                       group_lo=bounds[0, rate], group_hi=bounds[1, rate]))
    path = ROOT / "observed_only_paired.csv"
    result = pd.DataFrame(output)
    result.to_csv(path, index=False)
    write(ROOT / "observed_score_receipt.json", dict(code=sha_file(__file__), probe=sha_file(note),
          products={path.name: sha_file(path)}))


def main():
    location = OUT / "42"
    artifact = ROOT / "comparator_leads.csv.gz"
    proof = ROOT / "comparator_receipt.json"
    assert read_json(proof)["products"][artifact.name] == sha_file(artifact)
    direct = pd.read_csv(artifact)
    frozen = set(direct.arm)
    prepared = checked(location, "physical_leads.csv.gz")
    prepared = pd.concat([prepared[~prepared.arm.isin(frozen)], direct], ignore_index=True)
    pairs = [(arm, ref) for arm in ARMS for ref in REFERENCES]
    pairs.extend(("shared_recurrent", name) for name in (*ARMS, "recurrent") if name != "shared_recurrent")
    labels = {
        "native": "Native DiPred",
        "simple_refit": "SimpleRes refit",
        CENTER: "Released strongest forecast",
        "expanded_blank": "Fixed expanded direct",
        "source_history": "Fixed source two directions",
        "shared_recurrent": "Shared recurrent state",
        "shared_parallel": "Matched non-recurrent",
        "observed_persistence": "Persistent observed state",
    }
    scored = save(ROOT / "forecast_score", prepared, pairs, labels,
                  dict(training=sha_file(location / "receipt.json"), comparator=sha_file(proof), code=sha_file(__file__)))
    support_scores()
    all_temporal = pd.concat([checked(TEMPORAL / str(s), "physical_leads.csv.gz") for s in (42, 7, 109)])
    all_temporal = pd.concat([all_temporal[~all_temporal.arm.isin(frozen)], direct], ignore_index=True)
    temporal_pairs = [(a, b) for a in ("middle_blank", "middle_signed", "mixed_blank", "mixed_signed") for b in sorted(frozen)]
    tab = comparisons(all_temporal, temporal_pairs)
    filename = ROOT / "matched_comparators_temporal.csv"
    tab.to_csv(filename, index=False)
    write(ROOT / "matched_comparators_temporal_receipt.json", dict(
          code=sha_file(__file__), comparator=sha_file(proof),
          fits={str(seed): sha_file(TEMPORAL / str(seed) / "receipt.json") for seed in (42, 7, 109)},
          products={filename.name: sha_file(filename)}))
    print(scored.query("rate == 0 & checkpoint == 480 & view == 'full' & metric == 'mse' & arm == 'shared_recurrent'")
          [["scope", "reference", "effect_pct", "file_lo", "file_hi", "group_lo", "group_hi"]]
          .round(6).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
