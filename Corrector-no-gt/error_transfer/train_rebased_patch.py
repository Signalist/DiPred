"""Train all boundary initializations from the same physical rollout schedule."""
import argparse

from flow import Native
from .data import Episodes, ROOT
from .rebased_patch_state import ARMS, RebasedPatchState
from .train_signed_field import R, load as load_model, partitions, plan, train

TAG = "rebased_patch_state"


def paths(arm, seed):
    stem = f"{TAG}_{arm}_{seed}"
    return ROOT/"weights"/(stem+".pt"),ROOT/"weights"/(stem+"_resume.pt"),R/(stem+"_curve.csv")


def load(arm, seed):
    return load_model(arm, seed, RebasedPatchState, paths)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--arms",choices=ARMS,nargs="+",default=ARMS)
    args=parser.parse_args()
    native=Native()
    fit,held=partitions(Episodes("dipred","fit"))
    schedule=plan(fit,args.seed)
    for arm in args.arms:
        train(native,fit,held,schedule,arm,args.seed,RebasedPatchState,paths)
