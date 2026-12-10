"""Keep the same support and outer fitting after swapping in a stronger legal reference."""
import argparse
from pathlib import Path
import torch
import adapt_train as t
from adapt_score import Biv
from fit_state import load_split,device
from state_data import file_hash
from process import Process

def setup():
    oldload=t.load;finger=t.fingerprints;ref=Biv()
    def calc(role):
        d=oldload(role);raw=load_split(role);v=d['base']
        with torch.no_grad():
            q=torch.cat([ref(x.cuda(),b.cuda(),a.cuda()).cpu() for x,b,a in zip(raw['x'].split(8),raw['b'].split(8),v.split(8))])
        return dict(rows=d['rows'],base=q)
    def ids(role):
        v=finger(role);v.update(biv=file_hash(t.STUDY/'mean/biv_42_2250.pt'),biv_setup=file_hash(Path(__file__)));return v
    t.TMP=t.TMP.with_name('dipred-v5-adapt-biv');t.fingerprints=ids;t.load=calc;t.Calibrator=Process

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--arms',nargs='+',default=['process','process_noadapt','process_q']);p.add_argument('--seeds',type=int,nargs='+',default=[42]);p.add_argument('--steps',type=int,default=1800);p.add_argument('--tag',default='_biv');a=p.parse_args();device();setup()
    tr=t.prepare('fit');va=t.prepare('source_selection')
    for s in a.seeds:
        for arm in a.arms:t.fit(arm,s,a.steps,tr,va,a.tag)
