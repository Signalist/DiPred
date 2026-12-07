"""Run the identical 960-update experiment under an additional preregistered seed."""

import argparse

from acquire_poitiers import sha_file, write
import extend_mixed_budget as study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(7, 109), required=True)
    seed = parser.parse_args().seed
    # Retain the original measured training code and its identity for every seed.
    study.SEED = seed
    study.OUT = study.ROOT / f"budget_seed{seed}"
    study.run()
    receipt = study.OUT / "receipt.json"
    write(study.ROOT / f"budget_seed{seed}_runner.json", dict(
        launcher=sha_file(__file__), experiment=sha_file(study.__file__), seed=seed,
        fit=sha_file(receipt),
    ))


if __name__ == "__main__":
    main()
