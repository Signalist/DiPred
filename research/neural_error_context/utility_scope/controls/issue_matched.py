"""Source-normalized budget-matched signed affine comparator."""
import torch
from affine_stack import Affine
from fields import KEYS
from seven_bank import HERE
class MatchedAffineIssue:
    def __init__(self,budget=1200,seed=42):
        self.net=Affine().cuda().eval()
        self.net.load_state_dict(torch.load(HERE/f'affine_matched_{seed}_{budget}.pt',map_location='cuda')['weights'])
    @torch.inference_mode()
    def from_fields(self,x,fields):
        bank=torch.stack([fields[k] for k in KEYS],2) if isinstance(fields,dict) else fields
        return self.net(x,bank)
