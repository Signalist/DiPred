"""Fit spatial, pointwise and framewise gated coefficient heads on identical trajectories."""
import argparse

from flow import Native
from .data import Episodes,ROOT
from .gated_patch_state import ARMS,build
from .train_signed_field import R,load as read,partitions,plan,train

TAG="gated_patch_state"


def paths(arm,seed):
    stem=f"{TAG}_{arm}_{seed}"
    return ROOT/"weights"/(stem+".pt"),ROOT/"weights"/(stem+"_resume.pt"),R/(stem+"_curve.csv")


def load(arm,seed):
    return read(arm,seed,build,paths)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--arms",choices=ARMS,nargs="+",default=ARMS)
    args=parser.parse_args()
    native=Native()
    fit,held=partitions(Episodes("dipred","fit"))
    schedule=plan(fit,args.seed)
    for arm in args.arms:
        train(native,fit,held,schedule,arm,args.seed,build,paths)
