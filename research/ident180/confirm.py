"""Replay the sealed confirmation panel. Workers can consume disjoint named arms."""
import argparse
from .evaluate import run
from .common import *
def evaluate(task,stage,selected=None):
    sealed=load(HERE/'protocol/seal.json')
    names=selected or sealed['arms'][task]
    if not set(names).issubset(sealed['arms'][task]):raise ValueError('unsealed arm')
    for name in names:
        for seed in SEEDS:run(task,name,seed,stage,name in sealed['actual_replay'][task])
        print(stage,task,name,flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('task',choices=['A','B'])
    parser.add_argument('stage',choices=['outer','numerical']);parser.add_argument('arms',nargs='*')
    args=parser.parse_args();evaluate(args.task,args.stage,args.arms)
