"""Independently retrain on full, shared sparse, and last-frame input."""

import argparse
from pathlib import Path

from context_model import CONTEXTS
from kinematics_data import digest
from sampling_context.train_context import RESULT, main, write


def run(seed, scope):
    CONTEXTS[1]["last_only"] = (1,1)
    CONTEXTS[2]["last_only"] = (1,1)
    selected = (scope,scope)
    main(seed,selected)
    folder = RESULT / f"fixed_{scope}_{scope}_{seed}"
    write(folder/"fixed_receipt.json",dict(wrapper=digest(Path(__file__)),input_context=scope,
          model_receipt=digest(folder/"receipt.json"),new_native_denoises=0))


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("context",choices=("full","sparse_short","last_only"))
    cli.add_argument("--seed",type=int,default=42)
    a=cli.parse_args()
    run(a.seed,a.context)
