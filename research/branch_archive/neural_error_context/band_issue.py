"""Secondary head, one raw observed physical trajectory in and one corrected trajectory out."""
import argparse
import os
import sys
from pathlib import Path
if __name__=='__main__' and os.environ.get('DIPRED_BAND_CLI')!='1':
    entry=Path(__file__).resolve()
    os.execvpe('bash',['bash','-c','source "$1" && shift && exec "$@"','band',str(entry.parent/'setup.sh'),sys.executable,str(entry),*sys.argv[1:]],dict(os.environ,DIPRED_BAND_CLI='1'))
import numpy as np
import torch
from dataset_v5 import ROOT,Reference,file_hash
from band_train import frozen
from band_transfer import analyse,deploy,BandHead
from spectral_state import prior_fields
from spectral_history import SpectralHistory
from issue import Issue
from state_data import UNIT

class BandIssue:
    def __init__(self,arm='signed',seed=42):
        self.hist=SpectralHistory();self.ref=Reference();self.n=frozen()
        self.native=Issue('strong');self.arm=arm
        self.head=BandHead(arm).cuda().eval()
        self.head.load_state_dict(torch.load(ROOT/f'band_{arm}_{seed}.pt')['weights'])
    @torch.inference_mode()
    def from_issued(self,x,b,v):
        h,e=prior_fields(self.hist.hist,x);s=self.hist.from_prior(x,h,e);q=self.ref(x,b,v)
        a=self.n(x,q,h,e,s);by,coords=analyse(x,q,s,a,self.arm=='no_q')
        return deploy(self.head,by,coords,a)
    @torch.inference_mode()
    def predict(self,x):
        if x.ndim==4:x=x[None]
        if x.shape[1:]!=(2,20,32,64):raise ValueError('expected [B,2,20,32,64] physical history')
        v,z=self.native._prepare(x);b=v-UNIT*z[:,82:122].reshape_as(x)
        return self.from_issued(x,b,v)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('history');a.add_argument('output');a.add_argument('--arm',default='signed');a.add_argument('--seed',type=int,default=42)
    k=a.parse_args();x=torch.tensor(np.load(k.history,allow_pickle=False),device='cuda',dtype=torch.float32);p=BandIssue(k.arm,k.seed).predict(x).cpu().numpy();np.save(k.output,p)
