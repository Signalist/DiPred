"""Point forecasts given only physical X and one physical reference q."""
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parent
UNIT=.02
ARMS=('residual','aug','direct_y','history_y','response')
class Block(nn.Module):
    def __init__(self,w,dilation):
        super().__init__()
        self.conv=nn.Conv2d(w,w,3,dilation=dilation,padding=dilation)
        self.mix=nn.Conv2d(w,w,1)
    def forward(self,x):
        return x+self.mix(F.silu(self.conv(x)))

class ReferenceNet(nn.Module):
    def __init__(self,arm,width=48):
        super().__init__()
        if arm not in ARMS: raise ValueError(arm)
        self.arm=arm
        self.hist=nn.Conv2d(42,width,3,padding=1)
        self.q=nn.Conv2d(40,width,3,padding=1,bias=False)
        self.core=nn.Sequential(*[Block(width,d) for d in (1,2,4)])
        self.read=nn.Conv2d(width,40,1)
        nn.init.zeros_(self.read.weight)
        nn.init.zeros_(self.read.bias)
    def forward(self,x,q):
        if x.shape!=q.shape or x.shape[1:]!=(2,20,32,64):
            raise ValueError('expected X and q as [batch,2,20,32,64]')
        m=x.mean(2,keepdim=True)
        h=torch.cat((m[:,:,0]/.1,((x-m)/UNIT).flatten(1,2)),1).contiguous(memory_format=torch.channels_last)
        rel=((q-m)/UNIT).flatten(1,2)
        if self.arm=='history_y':
            # Give the same width/parameter budget to the backbone-suppression control via X alone.
            rel=((x.flip(2)-m)/UNIT).flatten(1,2)
        s=self.q(rel.contiguous(memory_format=torch.channels_last))
        h=self.hist(h)
        if self.arm=='response':
            h=self.core(F.silu(h))
            h=h+(1+h.tanh())*s
        else:
            h=self.core(F.silu(h+s))
        d=self.read(h).float().reshape_as(x)
        base=m if self.arm in ('direct_y','history_y') else q
        return base+UNIT*d

def make_reference(arm,train_init=False):
    if arm.startswith('boundary_'):
        from ref_boundary import BoundaryNet
        return BoundaryNet(arm,train_init)
    if arm in ('proxy_state','proxy_physical'):
        from ref_proxy import ProxyNet
        return ProxyNet(arm,train_init)
    if arm in ('normraw','gauge','gauge_amp'):
        from ref_gauge import GaugeNet
        return GaugeNet(arm)
    if arm in ('law_defect','kinematic'):
        from ref_defect import DefectNet
        return DefectNet(arm,train_init)
    return ReferenceNet(arm)

def load_reference(arm='response',seed=42,device='cuda',tag=''):
    m=make_reference(arm).to(device=device,memory_format=torch.channels_last)
    ck=torch.load(ROOT/f'ref_{arm}_{seed}{tag}.pt',map_location=device)
    m.load_state_dict(ck['weights'])
    return m.eval()
