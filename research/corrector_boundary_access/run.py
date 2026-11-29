"""Train or reproduce the frozen endpoint-access study."""
from argparse import ArgumentParser
from pathlib import Path

from research.corrector_residual_feedback.data import guard
from research.corrector_residual_feedback.run import references
from research.corrector_window_study.data import RAW

from .protocol import OUT, grid, register


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("register","endpoint","all","evaluate","audit"))
    parser.add_argument("--raw",type=Path,default=RAW)
    args=parser.parse_args()
    register(args.raw)
    if args.action=="register":
        return
    if args.action=="audit":
        from .release import deliver
        deliver(guard(OUT))
        return
    from reliability.backbone import configure
    from .data import study
    from .fit import Trainer
    from .model import design, historical_residual

    configure()
    subject=study(args.raw)
    if args.action=="evaluate" or (OUT/"FROZEN.json").is_file():
        from .evaluate import evaluate
        evaluate(subject,guard(OUT))
        return
    train=subject.get("train")[0]
    history=historical_residual(train.x,train.previous_p)
    initial=references()[2]
    name="R-endpoint_MSE"
    feature=design(train.x,train.p,subject.norm,subject.scale,"R-endpoint",history)
    record=Trainer("main",train,feature,history,subject.scale,subject.schedule,initial).fit(name,grid()[name],{})
    if args.action=="all":
        from .experiment import execute
        execute(subject,train,history,initial,record)


if __name__=="__main__":
    main()
