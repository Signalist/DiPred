"""Score signed and no-support ensembles trained on the same temporal origins."""

from pathlib import Path

import pandas as pd

from acquire_poitiers import sha_file
from ensemble_support import OUT as MASK
from match_ensemble_variance import OUT as SIGNED
from physical_scores import primary, scoreboard
from regime_data import CENTER, HISTORY
from score_calibration import SEEDS, full_references, long_budget
from score_components import checked

ROOT = Path(__file__).resolve().parent


def main():
    references, history = full_references(SEEDS)
    single, trained = long_budget(SEEDS, 0)
    tests = checked(MASK, "physical_leads.csv.gz")
    originals = checked(SIGNED, "physical_leads.csv.gz")
    rows = pd.concat([references, single, tests, originals], ignore_index=True)
    pairs = [(a, b) for a in ("diverse_times", "diverse_times_blank", "diverse_seeds_blank")
             for b in ("source_history", CENTER, HISTORY, "native", "simple_refit", "mixed_signed")]
    pairs += [("diverse_times", "diverse_times_blank"), ("diverse_seeds", "diverse_seeds_blank"),
              ("diverse_times", "time_ensemble_same_weight_mispaired"), ("diverse_times_blank", "diverse_seeds_blank")]
    labels = {
        "native": "Native DiPred", CENTER: "Released strongest forecast", "source_history": "Strong source forecast",
        "diverse_times": "Three signed specialists", "diverse_times_blank": "Three specialists without errors",
        "diverse_seeds": "Three mixed-origin seeds", "time_ensemble_same_weight_mispaired": "Frozen mismatched errors",
    }
    table = scoreboard(ROOT/"ensemble_support_score", rows, pairs, labels, (960,),
          dict(code=sha_file(__file__), experts=sha_file(SIGNED/"receipt.json"), masked=sha_file(MASK/"receipt.json"),
               long=trained, **history))
    primary(table, "diverse_times")


if __name__ == "__main__":
    main()
