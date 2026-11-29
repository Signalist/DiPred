"""Train and evaluate the preregistered anchored-history study."""
from argparse import ArgumentParser
from pathlib import Path

from reliability.backbone import configure
from research.corrector_spacetime_optimization.data import Study
from research.corrector_window_study.data import RAW, ROOT

NAME = "corrector_anchored_history"
OUT = ROOT/"results"/NAME
CACHE = ROOT/".cache"/NAME
FIGURES = ROOT/".User"/NAME
PRIOR = ROOT/"results/corrector_conditional_history"
REFINEMENT = ROOT/"results/corrector_history_free_refinement"
STRUCTURE = ROOT/"results/corrector_incremental_structure"
INNER = ("A0", "AR", "AE0", "AE1")
ARMS = (*INNER, "AE0_shuffle", "AE1_shuffle", "AE0_anchor", "AE1_anchor")


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("register","s3","pressure_s3","core","all"))
    parser.add_argument("--raw",type=Path,default=RAW)
    args=parser.parse_args()
    if args.action=="register":
        from .registration import register
        register()
        return
    if args.action in ("s3","pressure_s3"):
        from .references import train_s3
        from research.corrector.run import sha
        from research.corrector_window_study.data import read_json

        scopes=("main",)
        if args.action=="pressure_s3":
            frozen=read_json(OUT/"MAIN_FROZEN.json")
            assert all(sha(OUT/name)==digest for name,digest in frozen["bindings"].items())
            scopes=tuple(read_json(OUT/"experiment_plan.json")["outer"])
        configure()
        study=Study(OUT,CACHE,args.raw)
        data=study.triplets.get("train")
        for scope in scopes:
            train_s3(study,data,scope)
        return
    from .experiment import execute
    configure()
    execute(Study(OUT,CACHE,args.raw),args.action,FIGURES)


if __name__=="__main__":
    main()
