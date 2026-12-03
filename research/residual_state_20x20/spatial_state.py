"""Patch-preserving neural forecasters. T indexes physical frames throughout."""
import torch
from torch import nn
from torch.nn import functional as F

WIDTH = 16
CHANNELS = 320

def spatial(conv, x):
    n,t,h,w,c = x.shape
    a = x.reshape(n*t,h,w,c).permute(0,3,1,2)
    return conv(a).permute(0,2,3,1).reshape(n,t,h,w,-1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = nn.Linear(CHANNELS,WIDTH)
        self.time = nn.Linear(20,20)
        self.local = nn.Conv2d(WIDTH,WIDTH,3,padding=1)
        self.lead = nn.Parameter(torch.zeros(20,WIDTH))
    def forward(self,x):
        a = F.silu(self.input(x) + self.lead[None,:,None,None])
        # Every lead can inspect all twenty legal history/forecast feature pairs.
        context = self.time(a.transpose(1,4)).transpose(1,4)
        return F.silu(a + context + spatial(self.local,a))

class Direct(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.output = nn.Linear(WIDTH,32)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
    def forward(self,x):
        f = self.encoder(x)
        return self.output(f), f, f

class Increment(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.encoder = Encoder()
        self.initial = nn.Linear(2*WIDTH,WIDTH)
        self.transition = nn.Conv2d(WIDTH,WIDTH,3,padding=1)
        self.output = nn.Linear(2*WIDTH,32)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self,x,intervention=None):
        f = self.encoder(x)
        initial = self.initial(torch.cat((f[:,0],f.mean(1)),dim=-1)).tanh()
        if intervention=='zero_initial':
            initial=torch.zeros_like(initial)
        drive = f-f.mean(1,keepdim=True) if self.arm.endswith('_center') else f
        # Equal state width and number of learned connections for all arms.
        # Each channel group taps one lag, followed by a dense spatial convolution.
        if self.arm.startswith('fir') or self.arm=='removed':
            history = torch.cat((initial[:,None].expand(-1,4,-1,-1,-1),drive),dim=1)
            lags = (1,2,3,4) if self.arm.startswith('fir') else (0,0,0,0)
            groups = history.chunk(4,dim=-1)
            taps = torch.cat([v[:,4-l:24-l] for v,l in zip(groups,lags)],dim=-1)
            z = (drive+spatial(self.transition,taps)).tanh()
        else:
            states = [initial]*4
            lags = (1,1,1,1) if self.arm.startswith('k1') else (1,2,3,4)
            for ft in drive.unbind(1):
                parts=[]
                for i,lag in enumerate(lags):
                    src = states[-lag]
                    if self.arm.endswith('detach'):
                        # Keep the legal initial encoder trainable.
                        if len(states)-lag >= 4:
                            src=src.detach()
                    if intervention=='reset':
                        src=initial
                    elif intervention=='mismatch':
                        src=src.roll(1,0)
                    parts.append(src[...,i*4:i*4+4])
                prev=torch.cat(parts,-1).permute(0,3,1,2)
                states.append((ft+self.transition(prev).permute(0,2,3,1)).tanh())
            z=torch.stack(states[4:],1)
        return self.output(torch.cat((f,z),dim=-1)),z,f

def network(arm):
    if arm.startswith('direct'):
        return Direct()
    if arm=='simple_fit':
        from state_data import HERE
        from state_data import pack, unpack
        from research.corrector_simple_baseline.model import network as simple_network

        class Simple(nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder=simple_network('cpu')
                scale=torch.load(HERE/'weights/normalization.pt',map_location='cpu')
                self.register_buffer('offset',scale['mean'][:64])
                self.register_buffer('scale',scale['scale'][:64])

            def forward(self,x):
                h,b=(x[...,:64]*self.scale+self.offset).split(32,dim=-1)
                out=pack(self.encoder(unpack(h),unpack(b)))
                return out,out,out
        return Simple()
    return Increment(arm)

