import argparse
import torch
from fit_state import device
import adapt_train as t
from credit import local_credit,Credited
from motion import restore_motion
from state_data import file_hash

def add(pack):
    law=restore_motion()
    return torch.cat([local_credit(law,x) for x in pack['x'].split(10)])
def wrapped(d,ix,which):
    return [*[a[ix].float() for a in [*d['common'],*d[which]]],d['credit'][ix].float()]
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--arms',nargs='+',default=['credit','credit_shared','credit_source']);ap.add_argument('--seeds',nargs='+',type=int,default=[42]);ap.add_argument('--steps',type=int,default=1800);ap.add_argument('--biv',action='store_true');ap.add_argument('--long',action='store_true');a=ap.parse_args();device()
    if a.biv:
        from fit_biv import setup
        setup()
    tr=t.prepare('fit');va=t.prepare('source_selection')
    for d in (tr,va):d['credit']=add(d)
    t.get=wrapped;t.Calibrator=Credited
    tag=('_biv' if a.biv else '')+('_long' if a.long else '')
    for seed in a.seeds:
        for arm in a.arms:t.fit(arm,seed,a.steps,tr,va,tag)
