"""A local three-observation predictor trained on observed source subsequences only."""
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parent
def pool(a):
    w=a.shape[-2:];return F.avg_pool2d(F.pad(a.reshape(-1,1,*w),(2,2,2,2),mode='replicate'),5,1).reshape_as(a)
class Motion(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(10,24,3,padding=1),nn.SiLU(),nn.Conv2d(24,24,3,padding=1),nn.SiLU(),nn.Conv2d(24,6,1))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
    def forward(self,a,b,c):
        p=b-a;v=c-b;e=(p.square()+v.square())*.5
        s=(pool(e)+.025*e.mean((-2,-1),keepdim=True)+1e-12).sqrt()
        f=torch.cat((torch.asinh(c/.1),torch.asinh(v/s),torch.asinh(p/s),torch.log(s/.01).clamp(-12,10),torch.asinh((c-pool(c))/s)),1)
        dz=self.net(f.contiguous(memory_format=torch.channels_last)).reshape(len(c),2,3,*c.shape[-2:]).float()
        return c[:,:,None]+v[:,:,None]*c.new_tensor([1,2,4])[None,None,:,None,None]+dz*s[:,:,None]
def restore_motion(device='cuda'):
    m=Motion().to(device);m.load_state_dict(torch.load(ROOT/'motion.pt',map_location=device)['weights']);return m.eval().requires_grad_(False)
