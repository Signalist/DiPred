"""Physical prefix to a 20-frame field; the history refit has no backbone object."""
import os,sys
from pathlib import Path
if __name__=='__main__' and os.environ.get('DIPRED_SCOPE_CLI')!='1':
    exe=Path(__file__).resolve()
    os.execvpe('bash',['bash','-c','source "$1" && shift && exec "$@"','scope',str(exe.parent.parent/'controls'/'controls_env.sh'),sys.executable,str(exe),*sys.argv[1:]],dict(os.environ,DIPRED_SCOPE_CLI='1'))
import argparse
import torch
import numpy as np
from utility_scope.dynamics.train import HERE
from network import DefectNet,representation,issue
from seven_bank import SevenBank,V5
from spectral_history import SpectralHistory
from spectral_state import prior_fields
from anchored_transfer import Anchor,representation as history_features,action
from band_train import MixedField
from state_data import UNIT
from issue import Issue

class HistoryBank:
    def __init__(self):
        self.spec=SpectralHistory();self.anchor=Anchor('x_only').cuda().eval()
        self.anchor.load_state_dict(torch.load(V5/'anchor_x_only_multi_42.pt')['weights'])
        self.xnet=MixedField('xonly').cuda().eval()
        self.xnet.load_state_dict(torch.load(V5/'signed/mixed_source/mixed_xonly_42_1500.pt')['weights'])
    @torch.inference_mode()
    def __call__(self,x):
        h,e=prior_fields(self.spec.hist,x);s=self.spec.from_prior(x,h,e)
        xo=self.xnet(x,s,h,e,s);t=s+action(self.anchor,*history_features(x,e,h,e,s))
        return torch.stack((xo,xo,t,t,xo,s,s),2)

def restore(arm,seed=42,steps=1200):
    m=DefectNet(arm).cuda().eval()
    m.load_state_dict(torch.load(HERE/f'{arm}_{seed}_{steps}.pt',map_location='cuda')['weights'])
    return m

class LawIssue:
    def __init__(self,arm='field',seed=42,steps=1200):
        self.arm=arm;self.head=restore(arm,seed,steps)
        self.bank=HistoryBank() if arm=='history' else SevenBank()
        self.native=None if arm=='history' else Issue('strong')
    @torch.inference_mode()
    def __call__(self,x):
        if x.ndim==4:x=x[None]
        if self.native is None:bank=self.bank(x)
        else:
            v,z=self.native._prepare(x);b=v-UNIT*z[:,82:122].reshape_as(x);bank=self.bank(x,b,v)
        mode=self.arm if self.arm in ('history','raw_action') else 'full'
        return issue(self.head,*representation(x,bank,mode))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('history');p.add_argument('output');p.add_argument('--arm',default='field');p.add_argument('--seed',type=int,default=42);p.add_argument('--steps',type=int,default=1200);a=p.parse_args()
    x=torch.tensor(np.load(a.history,allow_pickle=False),device='cuda',dtype=torch.float32);np.save(a.output,LawIssue(a.arm,a.seed,a.steps)(x).cpu().numpy())
