"""Run the preregistered transfer diagnosis in causal stage order."""
from argparse import ArgumentParser
from pathlib import Path

from reliability.backbone import configure
from research.corrector_residual_feedback.data import guard
from research.corrector_spacetime_optimization.data import Study
from research.corrector_window_study.data import RAW

from .protocol import ANCHORED, CACHE, OUT, register
from .references import basis_from, fit_fixed_references, load_archive


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("register","references","develop","evaluate","all"))
    parser.add_argument("--raw",type=Path,default=RAW)
    args = parser.parse_args()
    configure()
    study = Study(OUT,CACHE,args.raw)
    register(study)
    if args.action == "register":
        return
    if args.action == "evaluate":
        from .evaluate import evaluate
        evaluate(study,guard(OUT))
        return
    lineage,reference,archive = load_archive()
    basis = basis_from(archive)
    train = study.triplets.get("train")
    dev,_,_ = study.get("development")
    models = fit_fixed_references(study,train,dev,lineage,reference,archive,basis)
    if args.action in ("develop","all"):
        from .development import develop
        frozen = develop(study,train,dev,lineage,reference,archive,basis,models)
        if args.action == "all":
            from .evaluate import evaluate
            evaluate(study,frozen)


if __name__ == "__main__":
    main()
