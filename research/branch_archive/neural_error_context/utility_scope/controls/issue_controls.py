"""Issue all fitted comparators on a single shared bank of seven physical fields."""
import json
import torch
from seven_bank import HERE
from fields import Fields,KEYS
from stack_heads import HEADS

class ControlSuite:
    def __init__(self,seed=42,arms=('activity','spatial','band'),bank=None):
        self.heads={}
        self.bank=bank
        self.coeffs=torch.tensor(json.loads((HERE/'global_weights.json').read_text())['weights'],device='cuda',dtype=torch.float32)
        for arm in arms:
            net=HEADS[arm]().cuda().eval()
            saved=torch.load(HERE/f'control_{arm}_{seed}.pt',map_location='cuda')
            net.load_state_dict(saved['weights'])
            self.heads[arm]=net

    @torch.inference_mode()
    def from_fields(self,x,fields):
        bank=torch.stack([fields[k] for k in KEYS],2) if isinstance(fields,dict) else fields
        outs={'seven_global':(bank*self.coeffs.view(1,1,7,1,1,1)).sum(2)}
        outs.update({'seven_'+k:net(x,bank) for k,net in self.heads.items()})
        return outs

    @torch.inference_mode()
    def __call__(self,x,b,v):
        if self.bank is None:self.bank=Fields()
        return self.from_fields(x,self.bank(x,b,v))
