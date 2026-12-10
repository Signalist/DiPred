"""Score expanded-source state experiments against their matching controls."""

import argparse
from pathlib import Path

from acquire_poitiers import sha_file
from regime_data import CENTER, HISTORY
from score_components import checked
from score_views import save


ROOT = Path(__file__).resolve().parent
REFERENCES = ("native", CENTER, HISTORY, "expanded_blank", "source_history")
EXPERIMENTS = {
    "anchor": {
        "expanded_source_one": "Expanded-source one direction",
        "expanded_source_two": "Expanded-source two directions",
    },
    "identified_transition": {
        "recurrent": "Identified recurrent transition",
        "parallel": "Identified parallel transition",
        "misaligned": "Misaligned observed errors",
        "unsigned": "Unsigned observed errors",
        "blank": "Observed errors masked",
    },
    "temporal_coverage": {
        "mixed_signed": "Mixed origins, signed",
        "mixed_blank": "Mixed origins, masked",
        "middle_signed": "Middle origins, signed",
        "middle_blank": "Middle origins, masked",
        "expanded_signed": "Endpoint origins, signed",
    },
    "reference_space": {
        "full_signed": "Signed free-field increment",
        "full_unsigned": "Unsigned free-field increment",
        "full_shift": "Shifted free-field increment",
        "full_blank": "Masked free-field increment",
        "in_plane": "Matched in-plane increment",
    },
}
LABELS = {
    "native": "Native DiPred",
    CENTER: "Released strongest forecast",
    "expanded_blank": "Frozen expanded direct forecast",
    "source_history": "Earlier source two directions",
    "expanded_source_two": "Expanded-source two directions",
}


def main(experiment, seed):
    directory = ROOT / experiment / str(seed)
    arms = EXPERIMENTS[experiment]
    rows = checked(directory, "physical_leads.csv.gz")
    baseline = list(REFERENCES)
    if experiment in ("identified_transition", "reference_space"):
        baseline.append("expanded_source_two")
    pairs = [(arm, reference) for arm in arms for reference in baseline]
    best = next(iter(arms))
    pairs.extend((best, other) for other in arms if other != best)
    if experiment == "temporal_coverage":
        pairs.extend([("middle_signed", "middle_blank"), ("mixed_blank", "middle_blank")])
    if experiment == "anchor":
        pairs.append(("expanded_source_two", "expanded_source_one"))
    table = save(
        ROOT / "additional_score" / experiment / str(seed),
        rows,
        pairs,
        {**LABELS, **arms},
        dict(kind=experiment, seed=seed, code=sha_file(__file__), fit=sha_file(directory / "receipt.json")),
    )
    columns = ["scope", "arm", "reference", "effect_pct", "file_lo", "file_hi", "group_lo", "group_hi"]
    selected = table.query("checkpoint == 480 & rate == 0 & view == 'full' & metric == 'mse'")
    print(selected[columns].round(6).to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=tuple(EXPERIMENTS))
    parser.add_argument("--seed", type=int, choices=(42, 7, 109), default=42)
    args = parser.parse_args()
    main(args.experiment, args.seed)
