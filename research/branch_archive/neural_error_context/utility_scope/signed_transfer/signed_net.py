"""Compatible directed and unconstrained neural updates for a frozen history forecast."""
import torch
from torch import nn

BASE_ARMS=("signed","magnitude","mispaired","history","free")
FREE_ARMS=("free","history_free","magnitude_free","mispaired_free")
ARMS=BASE_ARMS+FREE_ARMS[1:]

class Innovation(nn.Module):
    def __init__(self,inputs,arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm=arm
        self.features=nn.Sequential(
            nn.Conv3d(inputs,28,1),nn.SiLU(),
            nn.Conv3d(28,28,(3,1,1),padding=(1,0,0),groups=28),nn.SiLU(),
            nn.Conv3d(28,28,(1,3,3),padding=(0,1,1)),nn.SiLU(),
            nn.Conv3d(28,28,1),nn.SiLU(),
        )
        self.final=nn.Conv3d(28,128,1)
        nn.init.zeros_(self.final.weight)
        nn.init.zeros_(self.final.bias)

    def forward(self,base,odd,direction,scale,sign=None,details=False):
        angular=direction
        if self.arm in ("magnitude","magnitude_free"):
            odd=odd.abs()
            angular=angular.abs()
        if sign is not None:
            if self.arm not in ("mispaired","mispaired_free"):
                raise ValueError("Only the correspondence control takes training signs")
            odd=odd*sign
            angular=angular*sign
        inputs=torch.cat((base,odd,angular.asinh()),-1)
        latent=self.features(inputs.movedim(-1,1).contiguous())
        raw=self.final(latent).movedim(1,-1)
        if self.arm in FREE_ARMS:
            norm=(raw.square().mean(-1,keepdim=True)+1e-10).sqrt()
            field=raw*(2*(norm/2).tanh()/norm)
        else:
            gain=2*(raw.mean(-1,keepdim=True)/2).tanh()
            field=gain*direction
        out=field*scale[...,None]
        return (out,latent) if details else out

def channel_count(sample):
    return sum(sample[k].shape[-1] for k in ("mag","odd","u"))
