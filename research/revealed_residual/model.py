"""Memory conditions a new issue. Its residual boundary is always zero."""
import torch
from torch import nn
from research.dy_residual.model import ResidualIF
from research.corrector_simple_baseline.model import SimpleCorrector
from .data import HERE,CFG,read_json

ARMS=("Simple-M0","Simple-M1","DY-M0","DY-M1","IF-single-M1","Simple-last","Simple-raw","SimpleWide-M1")


def condition(h,b,old_h,old_b,old_r,valid):
    # Physical memory stores last issued B, its revealed R, origin (t-20) and lead index.
    # Relative origin age is exactly one 20-frame block for every valid record.
    # The valid channel encodes this age (in blocks); zero means missing.
    mask=valid.reshape(-1,1,1,1,1).to(h)
    return (h,b,old_h,old_b,old_r,mask)


class Corrector(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.arm=arm
        self.simple=arm.startswith("Simple")
        if self.simple:
            self.head=SimpleCorrector()
            if arm=="SimpleWide-M1":
                self.head.net=nn.Sequential(nn.Conv3d(10,30,3,padding=1),nn.SiLU(),
                    nn.Conv3d(30,31,3,padding=1),nn.SiLU(),nn.Conv3d(31,2,3,padding=1))
                nn.init.zeros_(self.head.net[-1].weight)
                nn.init.zeros_(self.head.net[-1].bias)
            else:
                self.head.net[0]=nn.Conv3d(10,8,3,padding=1)
        else:
            self.head=ResidualIF()
            for encoder in (self.head.interpolator,self.head.forecaster):
                encoder.context[0]=nn.Conv2d(200,22,1)
        stats=read_json(HERE.parent/"dy_residual/results/cache-fit.json")["native"]
        for name,key in [("mu","channel_mean"),("sd","channel_std")]:
            self.register_buffer(name,torch.tensor(stats[key]).view(1,2,1,1,1))
        self.register_buffer("leads",torch.arange(1,21).view(1,1,20,1,1)/20)

    def forward(self,h,b,old_h,old_b,old_r,mask):
        if self.arm.endswith("M0"):
            mask=torch.zeros_like(mask)
        prior=(old_b-self.mu)/self.sd
        feedback=old_r/CFG["unit"]
        if self.arm=="Simple-last":
            feedback=feedback[:,:,-1:].expand_as(b)
        elif self.arm=="Simple-raw":
            feedback=(old_h-self.mu)/self.sd
        field=h[:,:1]
        z=torch.cat(((h-self.mu)/self.sd,(b-self.mu)/self.sd,mask*prior,mask*feedback,
                     mask.expand_as(field),self.leads.expand_as(field)),1)
        if self.simple:
            return CFG["unit"]*self.head.net(z.contiguous(memory_format=torch.channels_last_3d))
        ctx=tuple(enc.context(z.flatten(1,2)) for enc in (self.head.interpolator,self.head.forecaster))
        schedule=[0] if self.arm.startswith("IF-single") else [0,5,10,15]
        # The last revealed residual belonged to the previous issue. The new
        # backbone starts from measured H[-1], so its own R(0)=0.
        path=self.head.rollout(ctx,self.head.zero_state(b),schedule)
        return CFG["unit"]*self.head.interpolator.trajectory(ctx[0],path.endpoints[-1])
