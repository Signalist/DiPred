"""Score the controlled support and source-held expert experiments."""

import argparse
from pathlib import Path

import pandas as pd

from acquire_poitiers import sha_file
import extend_mixed_budget as budget
from fit_expert_readout import OUT as READOUT
from fit_support_budget import OUT as SUPPORT
from fit_temporal_coverage import OUT as COVERAGE
from match_ensemble_variance import OUT as ENSEMBLE
from physical_scores import primary, scoreboard
from regime_data import CENTER, HISTORY
from replay_comparators import NAMES as BASELINES
from run_innovations import read_json
from score_components import checked

ROOT = Path(__file__).resolve().parent
SEEDS = (42, 7, 109)
REFERENCES = (CENTER, HISTORY, "source_history", "native", "simple_refit", "empirical", "mixed_signed")
REF_LABELS = {"native": "Native DiPred", CENTER: "Released strongest forecast", "source_history": "Strong source forecast",
              "mixed_signed": "Mixed-origin head, 960 updates"}


def full_references(seeds):
    normal = []
    receipts = {}
    for seed in seeds:
        p = COVERAGE / str(seed)
        const = checked(p, "physical_leads.csv.gz")
        normal.append(const[const.checkpoint.eq(0) & ~const.arm.isin(BASELINES)])
        receipts[str(seed)] = sha_file(p / "receipt.json")
    file = budget.ROOT / "comparator_leads.csv.gz"
    note = budget.ROOT / "comparator_receipt.json"
    assert read_json(note)["products"][file.name] == sha_file(file)
    return pd.concat([*normal, pd.read_csv(file)], ignore_index=True), dict(archive=receipts, competitors=sha_file(note))


def long_budget(seeds, active):
    paths = [budget.ROOT / f"budget_seed{s}" for s in seeds]
    data = pd.concat([checked(p, "physical_leads.csv.gz") for p in paths], ignore_index=True)
    return data.assign(checkpoint=active), {str(s): sha_file(p / "receipt.json") for s, p in zip(seeds, paths)}


def expert():
    holder = READOUT / "42"
    current = checked(holder, "physical_leads.csv.gz")
    refs, history = full_references([42])
    controls = ("expert_oof", "expert_lead_oof", "expert_equal", "expert_convex_attention", "expert_blank",
                "expert_absolute", "expert_mismatch")
    pairs = [("expert_signed", b) for b in (*controls, *REFERENCES)]
    pairs.extend((a, b) for a in ("expert_oof", "expert_equal", "expert_lead_oof", "expert_convex_attention")
                 for b in ("mixed_signed", CENTER, "source_history"))
    pairs.extend((a, "expert_equal") for a in ("expert_oof", "expert_lead_oof", "expert_convex_attention"))
    names = {**REF_LABELS, "expert_equal": "Three expert mean", "expert_oof": "Grouped source stack",
             "expert_signed": "Attention and free velocity", "expert_convex_attention": "Conditional convex experts",
             "expert_blank": "Attention with masked errors"}
    table = scoreboard(ROOT / "readout_score", pd.concat([current, refs], ignore_index=True), pairs, names,
                       (160, 480), dict(code=sha_file(__file__), fits=sha_file(holder / "receipt.json"), **history))
    primary(table, "expert_signed")


def support():
    anchors, history = full_references(SEEDS)
    normal, trained = long_budget(SEEDS, active=960)
    controls = [SUPPORT / str(s) for s in SEEDS]
    data = pd.concat([anchors, normal, *[checked(p, "physical_leads.csv.gz") for p in controls]], ignore_index=True)
    labels = {**REF_LABELS, "mixed_blank": "Errors masked", "mixed_abs": "Absolute observed errors",
              "mixed_mispaired": "Mispaired observed errors", "same_weight_reverse_sign": "Frozen sign reversal"}
    pairs = [("mixed_signed", b) for b in ("mixed_blank", "mixed_abs", "mixed_mispaired", "same_weight_reverse_sign",
              "same_weight_mispaired", "source_history", CENTER, "simple_refit")]
    table = scoreboard(ROOT / "support_score", data, pairs, labels, (960,),
          dict(code=sha_file(__file__), trained=trained,
               controls={str(s): sha_file(p / "receipt.json") for s, p in zip(SEEDS, controls)}, **history))
    primary(table, "mixed_signed")


def ensemble():
    anchors, history = full_references(SEEDS)
    others, more = long_budget(SEEDS, 0)
    points = checked(ENSEMBLE, "physical_leads.csv.gz")
    data = pd.concat([anchors, others, points], ignore_index=True)
    choices = ("diverse_times", "diverse_seeds", "diverse_times_seeds", "nine_readouts")
    pairs = [(a, b) for a in choices for b in REFERENCES]
    pairs += [(a, b) for a in choices for b in ("diverse_seeds", "diverse_times") if a != b]
    names = {**REF_LABELS, "diverse_times": "Three origins", "diverse_seeds": "Three mixed-origin seeds",
             "diverse_times_seeds": "Three origins and seeds", "nine_readouts": "Nine readouts"}
    table = scoreboard(ROOT / "ensemble_score", data, pairs, names, (960,),
          dict(code=sha_file(__file__), fit=sha_file(ENSEMBLE / "receipt.json"), long=more, **history))
    primary(table, "diverse_times")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    choices = {"expert": expert, "support": support, "ensemble": ensemble}
    cli.add_argument("kind", choices=choices)
    choices[cli.parse_args().kind]()
