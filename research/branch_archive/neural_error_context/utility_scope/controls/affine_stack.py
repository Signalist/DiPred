"""Same network as conventional spatial combination with signed affine instead of simplex weights."""
import argparse
import torch
from stack_heads import Spatial,HEADS
from issue_controls import ControlSuite
from fields import KEYS
from train_controls import data,fit
from seven_bank import ROLES,HERE
from fit_state import device

class Affine(Spatial):
    def forward(self,x,bank):
        mix=super().forward(x,bank)
        return mix+3.5*(mix-bank.mean(2))

class AffineIssue:
    def __init__(self,seed=42):
        self.net=Affine().cuda().eval()
        self.net.load_state_dict(torch.load(HERE/f'control_affine_{seed}.pt',map_location='cuda')['weights'])
    @torch.inference_mode()
    def from_fields(self,x,fields):
        z=torch.stack([fields[k] for k in KEYS],2) if isinstance(fields,dict) else fields
        return self.net(x,z)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--seed',type=int,default=42);cfg=a.parse_args()
    device();torch.set_num_threads(1);HEADS['affine']=Affine
    fit('affine',cfg.seed,1800,{r:data(r) for r in ROLES})
