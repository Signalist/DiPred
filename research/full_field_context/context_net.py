"""Matched local and spatially resolved full-history readouts on a 32 x 64 grid."""
from pathlib import Path
import math
import torch
from torch import nn
from torch.nn import functional as F
from state_data import UNIT

ROOT=Path(__file__).resolve().parent
class HistoryContext(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch=nn.Conv2d(42,24,4,stride=4)
        self.mix=nn.Sequential(nn.Linear(128,64),nn.SiLU(),nn.Linear(64,128))
        self.expand=nn.Conv2d(24,32*16,1)

    def forward(self,x,arm):
        h=x[:,2:].reshape(len(x),2,20,32,64)
        if arm=='rms':
            h=h.square().mean(2,keepdim=True).sqrt().expand_as(h)
        elif arm=='unordered':
            h=h.sort(2).values
        feat=F.silu(self.patch(torch.cat([x[:,:2],h.flatten(1,2)],1)))
        if arm not in ('patch','Panch'):
            feat=feat+self.mix(feat.flatten(2)).reshape_as(feat)
        return F.pixel_shuffle(self.expand(feat),4)

class ContextNet(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.arm=arm
        if arm in ('Ganch','Panch'):
            self.local=ContextNet('L').requires_grad_(False)
            self.context=HistoryContext()
            self.out=nn.Conv2d(32,40,1)
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)
            return
        width=68 if arm=='Lwide' else 32
        self.encoder=nn.Sequential(nn.Conv2d(122,width,1),nn.SiLU(),
            nn.Conv2d(width,width,3,padding=1,padding_mode='replicate'),nn.SiLU())
        self.head=nn.Conv2d(width,240,1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        if arm not in ('L','Lwide'):
            self.context=HistoryContext()

    def forward(self,z,other=None):
        if self.arm in ('Ganch','Panch'):
            feat=self.context(z[:,:42] if other is None else other,self.arm)
            return self.local(z)+UNIT*self.out(F.silu(feat)).reshape(len(z),2,20,32,64)
        h=self.encoder(z)
        if hasattr(self,'context'):
            history=z[:,:42] if other is None else other
            h=h+self.context(history,self.arm)
        out=self.head(h).reshape(len(z),2,20,6,32,64)
        a,b,c=out[:,:,:,3:].unbind(3)
        base=(b+F.silu(a)+F.silu(c))/math.sqrt(1.5)
        return UNIT*(base+F.silu(out[:,:,:,:3]).sum(3))/math.sqrt(1.75)

def saved(task,arm,seed):
    ck=torch.load(ROOT/f'{task}_{arm}_{seed}.pt',map_location='cuda')
    net=ContextNet(arm).cuda().eval()
    net.load_state_dict(ck['model'])
    return net

def predict(net,z,task):
    d=net(z)
    return UNIT*F.softplus(d/UNIT) if task=='risk' else d
