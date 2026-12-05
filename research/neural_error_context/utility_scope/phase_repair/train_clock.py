import argparse
import json
import train_phase as learner
from time_clock import TimeRepair
from local_data import HERE, SOURCE, digest, device, prepare

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--arms',nargs='+',choices=['time','time_history'],default=['time'])
    p.add_argument('--steps',type=int,default=900)
    p.add_argument('--seed',type=int,default=42)
    a=p.parse_args()
    device()
    learner.PhaseRepair=TimeRepair
    for arm in a.arms:
        ds=prepare(arm=='time_history')
        learner.train(ds,arm,a.seed,a.steps)
        path=HERE/f'{arm}_{a.seed}_{a.steps}_receipt.json'
        r=json.loads(path.read_text())
        r['clock_code']=digest(HERE/'time_clock.py')
        if arm=='time_history':
            r['center_sha']=digest(SOURCE/'expanded_hist_affine_42_1200.pt')
        path.write_text(json.dumps(r,indent=2)+'\n')
        del ds
