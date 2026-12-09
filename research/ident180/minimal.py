"""Replay one previously registered development trajectory per domain using the native deployment."""
import argparse,json
from .evaluate import run
from .common import DOMAINS,REF
def main(task,candidate,seed):
    ref=REF[task]
    values={}
    for name in dict.fromkeys([ref,candidate]):
        values[name]=run(task,name,seed,'dev',actual=True,single=True)
    ratios={d:values[candidate]['domain'][d]/values[ref]['domain'][d] for d in DOMAINS}
    print(json.dumps(dict(task=task,seed=seed,comparison=[candidate,ref],scope='three development episodes, nine real windows each',domain_ratios=ratios,physical=values),indent=2))
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('task',choices=['A','B']);parser.add_argument('candidate');parser.add_argument('--seed',type=int,default=42)
    args=parser.parse_args();main(args.task,args.candidate,args.seed)
