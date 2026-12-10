"""Summarize a pinned budget-extension run without selecting a checkpoint."""

import argparse
from pathlib import Path

from kinematics_data import digest
from sampling_context import score_context as comparison


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seeds",type=int,nargs="+")
    a = p.parse_args()
    roots = [comparison.HERE/"extended_runs"/str(seed) for seed in a.seeds]
    pins = {str(seed):digest(path/"budget_receipt.json") for seed,path in zip(a.seeds,roots)}
    comparison.SAVED = (360,600,720)
    out = comparison.HERE/"budget_results"
    comparison.score(roots,out)
    comparison.write(out/"budget_receipt.json",dict(wrapper=digest(Path(__file__)),
        budget_runs=pins,scoring_receipt=digest(out/"receipt.json"),
        checkpoints=list(comparison.SAVED),new_native_denoises=0))
