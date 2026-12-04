"""Supervised velocity readouts with fixed, global, or locally deforming coordinates."""
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
UNIT = .02
ARMS = ('fixed', 'global', 'local', 'envelope')
AGES = (0, 1, 3, 6)

class Wave(nn.Module):
    def __init__(self, task, arm):
        super().__init__()
        if task not in ('prefix', 'future') or arm not in ARMS:
            raise ValueError((task,arm))
        self.task, self.arm = task, arm
        self.horizon = 12 if task=='prefix' else 20
        past = 8 if task=='prefix' else 20
        channels = 2*past + 4 + (80 if task=='future' else 0)
        self.encode = nn.Sequential(nn.Conv2d(channels,24,1), nn.SiLU(),
            nn.Conv2d(24,24,3,padding=1,padding_mode='replicate'), nn.SiLU(),
            nn.Conv2d(24,24,3,padding=2,dilation=2,padding_mode='replicate'), nn.SiLU())
        self.velocity = nn.Conv2d(24,4,1)
        self.context = nn.Conv2d(24,8*self.horizon,1)
        self.read = nn.Sequential(nn.Conv2d(21,24,1),nn.SiLU(),nn.Conv2d(24,2,1))
        for layer in (self.velocity,self.read[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x, native=None, direct=None, intervention=None):
        mean=x.mean(2,keepdim=True)
        h=(x-mean)/UNIT
        rms=h.square().mean(2).sqrt()
        info=[h.flatten(1,2),mean.squeeze(2)/.1,rms]
        if self.task=='future':
            info.extend([((direct-mean)/UNIT).flatten(1,2),((direct-native)/UNIT).flatten(1,2)])
            base=direct
        else:
            base=x[:,:,-1:]
        z=self.encode(torch.cat(info,1))
        n,_,height,width=z.shape
        t=self.horizon
        lead=torch.arange(1,t+1,device=x.device,dtype=x.dtype).view(1,1,t,1,1)
        vel=self.velocity(z).reshape(n,2,2,height,width)
        if self.arm=='global' or intervention=='global':
            vel=vel.mean((-2,-1),keepdim=True)
        velocity=3*(vel[:,0,:,None]+vel[:,1,:,None]*(lead/t)).tanh()
        if self.arm=='fixed' or intervention=='fixed':
            velocity=velocity*0
        yy,xx=torch.meshgrid(torch.arange(height,device=x.device),torch.arange(width,device=x.device),indexing='ij')
        fields=[]
        for age in AGES:
            dx,dy=(velocity*(lead+age)).unbind(1)
            grid=torch.stack((2*(xx-dx)/(width-1)-1,2*(yy-dy)/(height-1)-1),-1)
            value=rms if self.arm=='envelope' else h[:,:,-1-age]
            fields.append(F.grid_sample(value,grid.reshape(n,t*height,width,2),padding_mode='border',align_corners=True).reshape(n,2,t,height,width))
        frame=self.context(z).reshape(n,8,t,height,width)
        ref=(base-mean)/UNIT
        channels=torch.cat([frame,*fields,ref.expand(-1,-1,t,-1,-1),rms[:,:,None].expand(-1,-1,t,-1,-1),lead.expand(n,-1,-1,height,width)/t],1)
        d=self.read(channels.transpose(1,2).reshape(n*t,-1,height,width))
        return base+UNIT*d.reshape(n,t,2,height,width).transpose(1,2)

def restore(task,arm,seed):
    ck=torch.load(ROOT/f'{task}_{arm}_{seed}.pt',map_location='cuda')
    net=Wave(task,arm).cuda().eval()
    net.load_state_dict(ck['state'])
    return net
