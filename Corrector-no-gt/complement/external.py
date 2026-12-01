"""Run the frozen panels on a materialized cohort. Completion is tracked per atomic result."""
import argparse
from pathlib import Path
import numpy as np
from reliability.backbone import configure
from .data import OUT,SEEDS
from .seal import verify
from .trial import evaluate,ARMS,TRANSFER
from .diagnosis import diagnose

def main(tag,part):
    cfg=verify()
    if tag not in cfg['cohorts']:raise ValueError(tag)
    domain=cfg['cohorts'][tag]['reference']
    if part=='main':experiments=[(domain,SEEDS,ARMS)]
    elif part=='cross':experiments=[('airfoil',SEEDS,TRANSFER),('dipred',[42],TRANSFER)]
    else:
        for seed in SEEDS:
            path=OUT/f'fork_decisions_{tag}_{domain}_{seed}.csv.gz'
            if not path.exists() or (seed==42 and not (OUT/f'reliability_{tag}_{domain}.csv.gz').exists()):diagnose(tag,domain,seed)
        return
    expected=len(cfg['cohorts'][tag]['starts'])*len(cfg['cohorts'][tag]['records'])
    for kind,seeds,arms in experiments:
        for s in seeds:
            path=OUT/f'trial_{tag}_{kind}_{s}.npz'
            if path.exists():
                try:
                    with np.load(path) as a:
                        if len(a['re'])==expected and list(a['arm'])==list(arms) and a['values'].shape[2]==60:continue
                except (ValueError,OSError,EOFError):pass
            evaluate(tag,kind,domain,s,arms,tag,True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tag');p.add_argument('part',choices=['main','cross','fork'])
    a=p.parse_args();configure();main(a.tag,a.part)
