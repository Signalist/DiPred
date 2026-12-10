"""Four standalone, source-frozen heads; caller supplies the exact original or X-only affine field."""
import hashlib
import json
from pathlib import Path
import torch
from phase_net import PhaseRepair
from time_clock import TimeRepair

HERE=Path(__file__).resolve().parent


def read_head(arm,device='cuda'):
    lock=json.loads((HERE/'freeze_900.json').read_text())
    if arm not in lock['heads']:
        raise KeyError(arm)
    item=lock['heads'][arm]
    path=HERE/item['weights']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==item['sha256']
    ck=torch.load(path,map_location='cpu')
    assert (ck['arm'],ck['seed'],ck['steps'],ck['selected'])==(arm,42,900,item['step'])
    model=(TimeRepair if arm in ('time','time_history') else PhaseRepair)(arm)
    model.load_state_dict(ck['weights'])
    return model.to(device).eval().requires_grad_(False)


class FrozenHeads:
    def __init__(self,device='cuda'):
        self.models={arm:read_head(arm,device) for arm in ('time','direct','time_history','warp')}

    @torch.inference_mode()
    def from_centers(self,x,fields,affine,hist_affine):
        return {arm:model(x,fields,hist_affine if arm=='time_history' else affine)
                for arm,model in self.models.items()}
