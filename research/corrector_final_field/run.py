"""Train and evaluate the joint final-field loss study."""
from argparse import ArgumentParser
from pathlib import Path

from reliability.backbone import configure
from research.corrector_residual_feedback.data import guard
from research.corrector_window_study.data import RAW

from .loss import verify
from .protocol import OUT, register, study
from .train import train


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "all", "evaluate"))
    parser.add_argument("--raw", type=Path, default=RAW)
    args = parser.parse_args()
    plan = register()
    verify()
    configure()
    subject = study(args.raw)
    frozen_file = OUT / "FROZEN.json"
    if args.action == "train":
        train(subject)
        return
    from .evaluation import evaluate, freeze
    frozen = guard(OUT) if args.action == "evaluate" or frozen_file.exists() else freeze(subject, plan, train(subject))
    evaluate(subject, frozen)


if __name__ == "__main__":
    main()
