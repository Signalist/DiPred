"""Single-entry deployed comparator registry. Field estimators are shared for each issue."""
import torch
from fields import Fields,KEYS
from issue_controls import ControlSuite
from affine_stack import AffineIssue
from issue_matched import MatchedAffineIssue

class AllControls:
    def __init__(self,seed=42,matched=True):
        arms=('activity','spatial','band') if seed==42 else ('spatial','band')
        self.main=ControlSuite(seed,arms)
        self.affine=AffineIssue(seed)
        self.seed=seed;self.bank=None
        self.matched={k:MatchedAffineIssue(k) for k in (1200,2400)} if matched and seed==42 else {}

    @torch.inference_mode()
    def from_fields(self,x,fields):
        bank=torch.stack([fields[k] for k in KEYS],2) if isinstance(fields,dict) else fields
        out=self.main.from_fields(x,bank)
        out['seven_affine']=self.affine.from_fields(x,bank)
        for budget,head in self.matched.items():
            out[f'affine_matched_{budget}']=head.from_fields(x,bank)
        return out

    @torch.inference_mode()
    def __call__(self,x,b,v):
        if self.bank is None:self.bank=Fields()
        return self.from_fields(x,self.bank(x,b,v))
