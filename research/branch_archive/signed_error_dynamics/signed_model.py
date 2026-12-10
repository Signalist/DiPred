"""A physical-unit correction conditioned on a single native forecast."""
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from source_model import inputs, speeds
from driven import move
from state_data import UNIT

ROOT = Path(__file__).resolve().parent

def features(pixel, native, direct, mode="joint"):
    n = len(pixel)
    streams = inputs(pixel).reshape(n, 2, 4, 20, 32, 64)
    hist, forecast, _, _ = streams.unbind(2)
    # These identities recover the absolute observed mean without future observations.
    mean = (native - UNIT * forecast).mean(2, keepdim=True)
    if mode=='motion':
        ages = torch.arange(19, -1, -1, device=pixel.device)
        history = move(hist, speeds(pixel)[:, None] * ages)
        streams = torch.cat((history.unsqueeze(2), streams[:, :, 1:]), 2)
    identity = torch.ones_like(mean)
    identity[:, 1] = -1
    blocks = [streams.flatten(2, 3), mean, direct, direct-native, identity]
    if mode in ('fixed_phase','moving_phase','envelope','phase_q','phase_fir','phase_driven','phase_init'):
        lead = torch.arange(1,21,device=pixel.device)
        speed = speeds(pixel)[:,None]
        for age in (0,1,4,8):
            recent = hist[:,:,19-age:20-age].expand(-1,-1,20,-1,-1)
            if mode=='envelope':
                recent = hist.square().mean(2,keepdim=True).sqrt().expand_as(recent)
            blocks.append(move(recent, speed*(age+lead)) if mode!='fixed_phase' else recent)
    return torch.cat(blocks,2)

class Estimator(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.shared = nn.Conv2d(244, 32, 1)
        self.spatial = nn.ModuleList([nn.Conv2d(32,32,3,dilation=d,padding=d,
                                                padding_mode='replicate',groups=4) for d in (1,2,4)])
        self.out = nn.Conv2d(32, 20, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        if arm in ('fixed_phase','moving_phase','envelope','phase_q','phase_fir','phase_driven','phase_init'):
            self.frame = nn.Sequential(nn.Conv2d(24,20,1), nn.SiLU(), nn.Conv2d(20,1,1))
            nn.init.zeros_(self.frame[-1].weight)
            nn.init.zeros_(self.frame[-1].bias)
        if arm in ('driven','init','fir','phase_fir','phase_driven','phase_init'):
            self.gate = nn.Conv2d(32,20,1)
            nn.init.zeros_(self.gate.weight)
            nn.init.constant_(self.gate.bias,.6)
            self.kernel = nn.Parameter(torch.zeros(3))

    def forward(self, x, source_only=False):
        if self.arm == 'legacy':
            x = torch.cat((x[:,:,:80], torch.zeros_like(x[:,:,80:])), 2)
        if self.arm == 'absolute':
            x = torch.cat((x[:,:,:81],torch.zeros_like(x[:,:,81:121]),x[:,:,121:]),2)
        phase = x[:,:,122:]
        x = x[:,:,:122]
        other = torch.zeros_like(x) if self.arm in ('legacy','aware','absolute') else x.flip(1)
        h = F.silu(self.shared(torch.cat((x,other),2).flatten(0,1)))
        for layer in self.spatial:
            h = h + F.silu(layer(h))
        q = self.out(h).reshape(len(x),2,20,32,64)*UNIT
        if self.arm in ('fixed_phase','moving_phase','envelope','phase_q','phase_fir','phase_driven','phase_init'):
            # Eight contextual series per component plus four learned spatial channels per component.
            local = torch.cat((phase.reshape(len(x),2,4,20,32,64),
                      torch.stack([x[:,:,20:40],x[:,:,40:60],x[:,:,60:80],x[:,:,101:121]],2)),2)
            ctx = h.reshape(len(x),2,32,32,64)[:,:,:4,None].expand(-1,-1,-1,20,-1,-1)
            local = torch.cat((local,ctx),2)
            local = torch.cat((local,local.flip(1)),2).transpose(2,3).reshape(-1,24,32,64)
            q = q + self.frame(local).reshape_as(q)*UNIT
        if self.arm not in ('driven','init','fir','phase_fir','phase_driven','phase_init') or source_only:
            return q
        gate = self.gate(h).reshape_as(q).tanh()
        weights = self.kernel.softmax(0)
        states = [q[:,:,0]]
        for t in range(1,20):
            prev = q[:,:,t-1] if self.arm in ('fir','phase_fir') else states[-1]
            padded = F.pad(prev,(2,2,0,0))
            carried = gate[:,:,t]*(weights[0]*padded[...,:64]+weights[1]*prev+weights[2]*padded[...,4:])
            states.append(carried if self.arm in ('init','phase_init') else carried+q[:,:,t])
        return torch.stack(states,2)

def load_net(arm,seed):
    ck = torch.load(ROOT/f'{arm}_{seed}.pt',map_location='cuda')
    net = Estimator(arm).cuda().eval()
    net.load_state_dict(ck['model'])
    return net,ck['scale']
