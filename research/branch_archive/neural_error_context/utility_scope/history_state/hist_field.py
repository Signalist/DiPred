"""Correction around a legal frozen anchor, conditioned on the history model's own error by lead."""
from local_paths import torch
from operator_net import scale
from torch import nn

ARM_NAMES=('signed','no_backtest','square','generic','xonly','blend','mispair')
NAMES=('x','q','h','e','s','anchor','xanchor','transition','bias','err2','motion')

class HistoryField(nn.Module):
    def __init__(self,arm):
        super().__init__()
        if arm not in ARM_NAMES:raise ValueError(arm)
        self.arm=arm;width=34
        self.body=nn.Sequential(nn.Conv2d(300,width,3,padding=1),nn.SiLU(),
                    nn.Conv2d(width,width,3,padding=1),nn.SiLU(),nn.Conv2d(width,width,3,padding=1),nn.SiLU())
        self.out=nn.Conv2d(width,2*20*8,1);nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias)

    def forward(self,x,q,h,e,s,anchor,xanchor,transition,bias,err2,motion,details=False):
        if self.arm=='xonly':anchor=xanchor;q=s
        m,sd=scale(x)
        error=bias/sd;unc=(err2/sd.square()).clamp_min(0);motion=motion/sd
        if self.arm=='no_backtest':error=motion;unc=motion.square()
        if self.arm=='square':error=unc.clamp_min(1e-9).sqrt()
        if self.arm=='mispair':
            error=error.flip(2).roll((6,9),(-2,-1));unc=unc.flip(2).roll((6,9),(-2,-1))
        data=torch.cat([((f-m)/sd).asinh().flatten(1,2) for f in (x,q,h,e,s,anchor,transition)]+
                     [(m[:,:,0]/.1).asinh(),(sd[:,:,0]/.02).log().clamp(-12,8),error.asinh().flatten(1,2),unc.log1p().flatten(1,2)],1)
        feat=self.body(data);out=self.out(feat).float().reshape(len(x),2,20,8,*x.shape[-2:])
        weights=out[:,:,:,2:6].softmax(3)
        matched=(weights*error[:,:,None]).sum(3)
        if self.arm=='generic':
            # A conventional same-input field CNN uses all eight readouts linearly.
            correction=out.sum(3)*sd/(8**.5)
        elif self.arm=='blend':
            # Deliberately grant local convex competitors all six legal forecast fields.
            library=torch.stack((anchor,transition,s,q,h,e),3)
            logits=out[:,:,:,:6]+out.new_tensor([6.,0.,0.,0.,0.,0.])[None,None,None,:,None,None]
            target=(logits.softmax(3)*library).sum(3);correction=target-anchor
        else:
            correction=(out[:,:,:,0]+out[:,:,:,6].tanh()*matched)*sd
            correction=correction+out[:,:,:,1].tanh()*(transition-anchor)+out[:,:,:,7].tanh()*(s-anchor)
        pred=anchor+correction
        return (pred,anchor,correction,weights,feat) if details else pred
