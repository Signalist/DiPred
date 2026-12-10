"""Common source data realization and independently optimized paired source replications."""
import argparse
import json
import train_phase as learner
from phase_net import PhaseRepair
from time_clock import TimeRepair
from local_data import HERE,SOURCE,prepare,device,digest


def fit_time(ds,arm,seed,steps):
    learner.PhaseRepair=TimeRepair
    learner.train(ds,arm,seed,steps)
    path=HERE/f'{arm}_{seed}_{steps}_receipt.json'
    receipt=json.loads(path.read_text())
    receipt['clock_code']=digest(HERE/'time_clock.py')
    if arm=='time_history':
        receipt['center_sha']=digest(SOURCE/'expanded_hist_affine_42_1200.pt')
    path.write_text(json.dumps(receipt,indent=2)+'\n')


if __name__=='__main__':
    device()
    ds=prepare(False)
    for seed in (7,109):
        fit_time(ds,'time',seed,900)
        learner.PhaseRepair=PhaseRepair
        learner.train(ds,'direct',seed,900)
    fit_time(ds,'time',42,1800)
