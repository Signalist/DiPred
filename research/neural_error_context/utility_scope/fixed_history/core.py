"""The seven-slot history intervention uses exactly three distinct, native-free forecasts."""
import sys
from pathlib import Path
import torch
HERE=Path(__file__).resolve().parent
SCOPE=HERE.parent
for path in (SCOPE/'controls',SCOPE/'dynamics',SCOPE/'fixed_center'):
    if str(path) not in sys.path:sys.path.insert(0,str(path))
from scope_issue import HistoryBank
from affine_stack import Affine
from fields import KEYS
from network import representation,physical
from train_fixed import Increment
from state_data import file_hash

def history_slots(bank):
    if isinstance(bank,dict):
        x,t,s=(bank[k] for k in ('X','T','S'))
    else:
        x,t,s=bank[:,:,1],bank[:,:,2],bank[:,:,5]
    return torch.stack((x,x,t,t,x,s,s),2)

class FixedHistory:
    def __init__(self,seed=42):
        self.center=Affine().cuda().eval()
        cp=torch.load(HERE/'affine_matched_42_1200.pt',map_location='cuda')
        self.center.load_state_dict(cp['weights'])
        self.increment=Increment('signed').cuda().eval()
        self.increment.load_state_dict(torch.load(HERE/f'signed_{seed}_1200.pt',map_location='cuda')['weights'])
        self.bank=None

    @torch.inference_mode()
    def from_bank(self,x,bank,details=False):
        # Source/evaluator may supply the full seven-slot bank: only X,T,S are indexed.
        h=history_slots(bank)
        f,p,_=representation(x,h,'full')
        base=self.center(x,h)
        delta=physical((self.increment(f)[...,None]*p[...,7:,:]).sum(-2))
        return (base+delta,base,delta) if details else base+delta

    @torch.inference_mode()
    def __call__(self,x,details=False):
        if x.ndim==4:x=x[None]
        if self.bank is None:self.bank=HistoryBank()
        return self.from_bank(x,self.bank(x),details)
