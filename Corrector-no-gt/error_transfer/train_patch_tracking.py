"""Train patch tracking with direct signed changes and matched full-state controls."""
import argparse

from flow import Native
from .data import Episodes, ROOT
from .patch_tracking_model import ARMS, SignedLoss, build_model
from .train_signed_field import R, load as load_model, partitions, plan, train

TAG = "patch_tracking"


def paths(arm,seed):
    stem = f"{TAG}_{arm}_{seed}"
    return ROOT/"weights"/(stem+".pt"), ROOT/"weights"/(stem+"_resume.pt"), R/(stem+"_curve.csv")


def load(arm,seed):
    return load_model(arm,seed,build_model,paths)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    args=parser.parse_args()
    native=Native()
    fit,held=partitions(Episodes("dipred","fit"))
    schedule=plan(fit,args.seed)
    criterion=SignedLoss()
    for arm in args.arms:
        loss = criterion if arm.startswith("tracking_") else None
        train(native,fit,held,schedule,arm,args.seed,build_model,paths,loss)
