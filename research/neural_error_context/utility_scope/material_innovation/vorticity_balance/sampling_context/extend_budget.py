"""Refit the matched mixed-context screen with a longer shared update budget."""

import argparse
from pathlib import Path

from kinematics_data import digest
from sampling_context import train_context as training


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed",type=int,default=42)
    a=cli.parse_args()
    training.RESULT = training.HERE/"extended_runs"
    training.VALIDATIONS = (120,240,360,480,600,720)
    training.SAVED = (360,600,720)
    training.main(a.seed,None)
    folder = training.RESULT/str(a.seed)
    training.write(folder/"budget_receipt.json",dict(wrapper=digest(Path(__file__)),
        run_receipt=digest(folder/"receipt.json"),seed=a.seed,training_updates_per_arm=720,
        compared_checkpoints=list(training.SAVED),new_native_denoises=0))
