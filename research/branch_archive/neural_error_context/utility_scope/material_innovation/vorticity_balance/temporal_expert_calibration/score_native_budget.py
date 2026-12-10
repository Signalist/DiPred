"""Score 960-step chronological Native and its matched interventions."""

from pathlib import Path

import pandas as pd

from acquire_poitiers import sha_file
import extend_mixed_budget as budget
from fit_native_budget import OUT, SEEDS
from fit_temporal_coverage import OUT as OLD
from physical_scores import primary, scoreboard
from regime_data import CENTER, HISTORY
from replay_comparators import NAMES
from run_innovations import read_json
from score_components import checked


ROOT = Path(__file__).resolve().parent


def main():
    blocks, links = [], {}
    for seed in SEEDS:
        source = OUT / str(seed)
        origin = budget.ROOT / f"budget_seed{seed}"
        previous = OLD / str(seed)
        refs = checked(previous, "physical_leads.csv.gz")
        refs = refs[refs.checkpoint.eq(0) & ~refs.arm.isin(NAMES)]
        main = checked(origin, "physical_leads.csv.gz")
        controls = checked(source, "physical_leads.csv.gz")
        blocks.extend([main, controls, refs])
        links[str(seed)] = {key: sha_file(p / "receipt.json") for key, p in
                            (("control", source), ("trained", origin), ("reference", previous))}
    note = budget.ROOT / "comparator_receipt.json"
    path = budget.ROOT / "comparator_leads.csv.gz"
    assert read_json(note)["products"][path.name] == sha_file(path)
    rows = pd.concat([*blocks, pd.read_csv(path)], ignore_index=True)
    pairs = [("mixed_signed", b) for b in ("mixed_reverse_signed", "mixed_mask_signed", "mixed_strict_signed",
             "mixed_blank", "source_history", CENTER, HISTORY, "native", "simple_refit", "empirical")]
    pairs.extend([("mixed_strict_signed", "mixed_strict_blank"), ("mixed_blank", "mixed_strict_blank")])
    labels = {
        "native": "Native DiPred", CENTER: "Released strongest forecast", "source_history": "Strong source forecast",
        "mixed_signed": "Chronological Native", "mixed_reverse_signed": "Reversed Native",
        "mixed_mask_signed": "Explicit Native masked", "mixed_strict_signed": "Strict history",
    }
    table = scoreboard(ROOT / "native_budget_score", rows, pairs, labels, (960,),
                       dict(code=sha_file(__file__), fits=links, comparators=sha_file(note)))
    primary(table, "mixed_signed")


if __name__ == "__main__":
    main()
