import argparse
import adapt_train as t
from process import Process
from fit_state import device
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--arms',nargs='+',default=['process','process_noadapt','process_level','process_h','process_q']);p.add_argument('--seeds',nargs='+',type=int,default=[42]);p.add_argument('--steps',type=int,default=1800);p.add_argument('--tag',default='');a=p.parse_args();device()
    tr=t.prepare('fit');va=t.prepare('source_selection')
    t.Calibrator=Process
    for seed in a.seeds:
        for arm in a.arms:t.fit(arm,seed,a.steps,tr,va,a.tag)
