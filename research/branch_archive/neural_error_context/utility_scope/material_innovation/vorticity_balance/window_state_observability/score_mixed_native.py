"""Score replicated chronological-query and strict-history comparisons."""

from pathlib import Path

import pandas as pd

from acquire_poitiers import sha_file
from fit_mixed_native import ARMS, OUT
from regime_data import CENTER, HISTORY
from replay_comparators import NAMES
from run_innovations import read_json
from score_components import checked
from score_views import save

ROOT = Path(__file__).resolve().parent
SEEDS = (42, 7, 109)


def run():
    candidates = ("mixed_signed", "mixed_blank", *ARMS)
    paths = [OUT / str(seed) for seed in SEEDS]
    result = pd.concat([checked(p, "physical_leads.csv.gz") for p in paths], ignore_index=True)
    comparator = ROOT / "comparator_leads.csv.gz"
    receipt = ROOT / "comparator_receipt.json"
    assert read_json(receipt)["products"][comparator.name] == sha_file(comparator)
    result = pd.concat([result[~result.arm.isin(NAMES)], pd.read_csv(comparator)], ignore_index=True)
    pairs = [(a, b) for a in candidates for b in (CENTER, HISTORY, "source_history", "simple_refit", "empirical", "native")]
    pairs.extend((a, b) for a, b in (
        ("mixed_signed", "mixed_blank"), ("mixed_signed", "mixed_reverse_signed"),
        ("mixed_signed", "mixed_mask_signed"), ("mixed_signed", "mixed_strict_signed"),
        ("mixed_blank", "mixed_strict_blank"), ("mixed_strict_signed", "mixed_strict_blank"),
    ))
    labels = {
        "native": "Native DiPred", CENTER: "Released strongest forecast", HISTORY: "Released strict history",
        "source_history": "Fixed source two directions", "mixed_signed": "Chronological Native",
        "mixed_reverse_signed": "Reversed Native", "mixed_mask_signed": "Explicit Native masked",
        "mixed_strict_signed": "Strict history refit", "mixed_strict_blank": "Strict history, errors masked",
    }
    table = save(ROOT / "mixed_native_score", result, pairs, labels,
                 dict(code=sha_file(__file__), comparator=sha_file(receipt),
                      fits={str(seed): sha_file(f / "receipt.json") for seed, f in zip(SEEDS, paths)}))
    print(table.query("view=='full' & metric=='mse' & checkpoint==480 & rate==0 & arm=='mixed_signed'")
          [["scope", "reference", "effect_pct", "file_lo", "file_hi", "group_lo", "group_hi"]]
          .round(6).to_string(index=False), flush=True)


if __name__ == "__main__":
    run()
