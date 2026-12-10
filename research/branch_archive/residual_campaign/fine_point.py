"""Native resolution conditional point prediction; output is the increment to v."""
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
ROOT = Path(__file__).resolve().parent
UNIT=.02
ARMS=('physical','fine','coarse','unsigned','amplitude','contrast','detail','unrestricted','magnitude','fine_time','physical_time','coarse_time','probe_joint','probe_detached','aware_physical','aware_coarse','aware_fine','static')

def fields(z, f,absolute=False):
    n=len(z)
    hist, ref, cor=z[:,2:].reshape(n,3,2,20,32,64).unbind(1)
    lag=hist[:,:,[19,18,15,11]].flatten(1,2).unsqueeze(2).expand(-1,-1,20,-1,-1)
    diff=ref-torch.cat((hist[:,:,-1:],ref[:,:,:-1]),2)
    t=torch.linspace(0,1,20,device=z.device)[None,None,:,None,None].expand(n,1,20,32,64)
    phys=torch.cat((lag,ref,cor,diff,t),1).transpose(1,2).reshape(-1,15,32,64)
    stages=F.pixel_shuffle(f[...,128:].permute(0,1,4,2,3).reshape(-1,192,8,16),4)
    if absolute:
        obsmean=z[:,:2,None].expand(-1,-1,20,-1,-1).transpose(1,2).reshape(-1,2,32,64)
        raw=F.pixel_shuffle(f[...,:128].permute(0,1,4,2,3).reshape(-1,128,8,16),4)
        phys=torch.cat((phys,obsmean,raw),1)
    return phys, stages

def local_part(h):
    return h-F.avg_pool2d(F.pad(h,(1,1,1,1),mode='replicate'),3,1)

class ReplicatedConv(nn.Conv2d):
    def forward(self,x):
        padded=F.pad(x.float(),(1,1,1,1),mode='replicate')
        return F.conv2d(padded,self.weight,self.bias)

class FinePoint(nn.Module):
    def __init__(self,arm):
        super().__init__()
        if arm not in ARMS: raise ValueError(arm)
        self.arm=arm
        self.mode=arm.split('_time')[0].replace('aware_','')
        if arm.endswith('_time'):
            from point import Local,ROOT as JOINT
            self.prior=Local('difference')
            self.prior.load_state_dict(torch.load(JOINT/'difference.pt',map_location='cpu')['weights'])
            self.prior.requires_grad_(False)
        self.register_buffer('mean',torch.zeros(1,12,1,1))
        self.register_buffer('scale',torch.ones(1,12,1,1))
        self.encoder=nn.Sequential(nn.Conv2d(37 if arm.startswith('aware_') else 27,16,1),nn.SiLU(),
            ReplicatedConv(16,16,3),nn.SiLU())
        self.head=nn.Conv2d(16,2,1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        if arm.startswith('probe_'):
            self.probe=nn.Conv2d(16,2,1)

    def transformed(self,p,s):
        s=(s-self.mean)/self.scale
        if self.arm.endswith('_time'):
            clock=s.reshape(-1,20,12,32,64)
            s=(clock-clock.mean(1,keepdim=True)).flatten(0,1)
        if self.mode=='physical':
            q=p[:,8:14]
            if self.arm.startswith('aware_'):
                q=torch.cat((p[:,17:21],p[:,10:12]),1)
            pad=F.pad(q,(1,1,1,1),mode='replicate')
            s=torch.cat(((pad[:,:,1:-1,2:]-pad[:,:,1:-1,:-2])*.5,
                         (pad[:,:,2:,1:-1]-pad[:,:,:-2,1:-1])*.5),1)
        elif self.mode=='coarse':
            s=F.interpolate(F.avg_pool2d(s,4,4),scale_factor=4,mode='nearest')
        elif self.arm=='static':
            clock=s.reshape(-1,20,12,32,64)
            s=clock.mean(1,keepdim=True).expand_as(clock).flatten(0,1)
        elif self.arm=='unsigned':
            s=s.abs()
        elif self.arm=='magnitude':
            def rms(a):
                return F.avg_pool2d(F.pad(a.square(),(1,1,1,1),mode='replicate'),3,1).clamp_min(0.).sqrt()
            p,s=rms(p),rms(s)
        elif self.arm=='detail':
            s=local_part(s)
        return torch.cat((p,s),1).contiguous(memory_format=torch.channels_last)

    def from_fields(self,p,s):
        hidden=self.encoder(self.transformed(p,s))
        out=self.head(hidden).float()
        if self.arm.endswith('_time'):
            window=out.reshape(-1,20,2,32,64)
            out=(window-window.mean(1,keepdim=True)).flatten(0,1)
        elif self.arm=='amplitude':
            # A single conditional gain per window lead and component; preserves spatial direction.
            out=out.mean((-1,-2),keepdim=True)*p[:,10:12]
        elif self.arm!='unrestricted':
            out=local_part(out)
        return UNIT*out,hidden

    def forward(self,z,f):
        p,s=fields(z,f,self.arm.startswith('aware_'))
        with torch.autocast(z.device.type,dtype=torch.bfloat16,enabled=z.device.type=='cuda'):
            d,_=self.from_fields(p.half().float(),s.half().float())
        pred=d.reshape(len(z),20,2,32,64).transpose(1,2)
        if self.arm.endswith('_time'):
            pred=pred+self.prior(z)
        return pred

def load_fine(arm='fine',seed=42,device='cuda',tag=''):
    packet=torch.load(ROOT/f'fine_{arm}_{seed}{tag}.pt',map_location=device)
    m=FinePoint(arm).to(device=device,memory_format=torch.channels_last)
    m.load_state_dict(packet['weights'])
    return m.eval()
