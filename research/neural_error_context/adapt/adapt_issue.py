"""Return one source-frozen forecast from measured X, already-issued native b and strong direct v."""
import argparse
import numpy as np
import torch
from adapt_model import AdaptIssue
from process import ProcessIssue
from credit import CreditIssue
from radius_update import RadiusIssue

def restore_adapt(arm='process',seed=42,tag='_biv',device='cuda'):
    cls=(CreditIssue if arm.startswith('credit') else RadiusIssue if arm.startswith('radius') else ProcessIssue if arm.startswith('process') else AdaptIssue)
    return cls(arm,seed,tag,device)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('observed');p.add_argument('native');p.add_argument('strong');p.add_argument('output')
    p.add_argument('--arm',default='process');p.add_argument('--seed',type=int,default=42);p.add_argument('--tag',default='_biv');a=p.parse_args()
    inp=[torch.as_tensor(np.load(path,allow_pickle=False),dtype=torch.float,device='cuda') for path in (a.observed,a.native,a.strong)]
    single=inp[0].ndim==4
    if single:inp=[x[None] for x in inp]
    z=restore_adapt(a.arm,a.seed,a.tag)(*inp)
    np.save(a.output,(z[0] if single else z).cpu().numpy())
