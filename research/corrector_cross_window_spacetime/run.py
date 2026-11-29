"""Run the cross-window continuity study with held scores gated by freeze."""

from argparse import ArgumentParser
from pathlib import Path

from research.corrector_residual_feedback.data import guard
from research.corrector_window_study.data import RAW

from .protocol import OUT, register


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "prepare", "train", "evaluate", "audit", "all"))
    parser.add_argument("--raw", type=Path, default=RAW)
    args = parser.parse_args()
    register(args.raw)
    if args.action == "register":
        return
    if args.action == "audit":
        from .release import deliver
        deliver(guard(OUT))
        return

    from reliability.backbone import configure
    from .data import Study

    configure()
    study = Study(args.raw)
    if args.action == "evaluate" or (OUT / "FROZEN.json").is_file():
        frozen = guard(OUT)
        if args.action in ("evaluate", "all"):
            from .evaluate import evaluate
            evaluate(study, frozen)
        return
    if args.action == "prepare":
        from .preparation import prepare
        prepare(study)
        return

    from .train import train_all
    models = train_all(study)
    if args.action == "all":
        from .selection import select_and_freeze
        frozen = select_and_freeze(study, *models)
        from .evaluate import evaluate
        evaluate(study, frozen)


if __name__ == "__main__":
    main()
