"""Source-only bounded continuation of the registered conditional flow."""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
# In a complete checkout, use its versioned historical modules. Sparse
# experiment worktrees use a sibling full checkout or an explicit override.
OLD = Path(os.environ.get('DIPRED_BUDGET_RESEARCH', HERE.parent))
if not (OLD/'conditional_residual_transport'/'transport.py').is_file():
    if 'DIPRED_BUDGET_RESEARCH' in os.environ:
        raise FileNotFoundError(OLD/'conditional_residual_transport'/'transport.py')
    OLD = HERE.parents[2]/'DiPred-observed-wake-modes'/'research'
for folder in ['conditional_residual_transport', 'residual_joint_law', 'full_field_context',
               'reference_error_states', 'local_wave_crossings', 'signed_error_dynamics',
               'local_error_source', 'observed_wake_modes', 'residual_state_20x20'][::-1]:
    sys.path.insert(0, str(OLD / folder))
sys.path.extend([str(OLD.parent),str(OLD.parent.parent)])
import torch
from torch import nn
from transport import ResidualVelocity, ROOT, draw

class WidthVelocity(ResidualVelocity):
    def __init__(self, width=48, view='full'):
        nn.Module.__init__(self)
        self.view = view
        self.condition = nn.Sequential(nn.Conv2d(162, width, 1), nn.SiLU(),
                                       nn.Conv2d(width, width, 3, padding=1))
        self.state = nn.Conv2d(40, width, 3, padding=1)
        self.time = nn.Sequential(nn.Linear(5, width), nn.SiLU(), nn.Linear(width, width))
        self.local = nn.Sequential(nn.SiLU(), nn.Conv2d(width, width, 3, padding=1), nn.SiLU())
        self.coarse = nn.Sequential(nn.AvgPool2d(4), nn.Conv2d(width,width,3,padding=1),
                                    nn.SiLU(), nn.Conv2d(width,width,3,padding=1))
        self.out = nn.Conv2d(width, 40, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def encode(self,z,s):
        if self.view == 'scale':
            z = torch.zeros_like(z)
        if self.view == 'null':
            return self.condition(z.new_zeros(len(z),162,*z.shape[-2:]))
        return super().encode(z,s)

def weights(arm,width,view,step):
    if width==48 and view=='full' and step in (2400,4800):
        return ROOT / ('flow_'+arm+('_last' if step==2400 else '_extended')+'.pt')
    if width==48 and view=='null' and step==2400:
        return ROOT / 'flow_null_best.pt'
    return HERE/f'budget_{arm}_{width}_{view}_{step}.pt'

def restored(arm,width,view,step):
    net=WidthVelocity(width,view).cuda()
    ck=torch.load(weights(arm,width,view,step),map_location='cuda')
    assert ck['step']==step
    net.load_state_dict(ck['weights'])
    return net.eval().requires_grad_(False)
