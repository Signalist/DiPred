"""Local space-time critic or same-trunk supervised residual readout."""
import torch
from torch import nn
from torch.nn import functional as F


def stats(x):
    m=x.mean(2,keepdim=True)
    var=(x-m).square().mean(2)
    s=(F.avg_pool2d(var,7,1,3,count_include_pad=False)+.02*var.mean((-2,-1),keepdim=True)+1e-8).sqrt()[:,:,None]
    return m,s


def deltas(p,x,lag):
    return p-torch.cat((x[:,:,-lag:],p[:,:,:-lag]),2)


class PathNet(nn.Module):
    def __init__(self,mode):
        super().__init__();self.mode=mode
        self.observed=nn.Sequential(nn.Conv2d(44,16,3,padding=1),nn.SiLU(),nn.Conv2d(16,16,3,padding=1),nn.SiLU())
        self.encode=nn.Sequential(nn.Conv3d(37,24,(1,1,1)),nn.SiLU(),
                                  nn.Conv3d(24,20,(3,3,3),padding=1),nn.SiLU(),
                                  nn.Conv3d(20,16,(3,1,1),padding=(1,0,0)),nn.SiLU())
        self.read=nn.Conv3d(16,2,1)
        if mode=='direct':
            nn.init.zeros_(self.read.weight);nn.init.zeros_(self.read.bias)

    def context(self,x,bank):
        m,s=stats(x)
        h=self.observed(torch.cat((((x-m)/s).asinh().flatten(1,2),(m/s)[:,:,0].asinh(),s[:,:,0].log()),1))
        h=h[:,:,None].expand(-1,-1,bank.size(3),-1,-1)
        f=((bank-m[:,:,None])/s[:,:,None]).asinh().flatten(1,2)
        lead=torch.linspace(0,1,bank.size(3),device=x.device).view(1,1,-1,1,1).expand(len(x),1,-1,*x.shape[-2:])
        return torch.cat((h,f,lead),1),m,s

    def conditional(self,ctx,m,s,x,p):
        z=torch.cat((ctx,((p-m)/s).asinh(),(deltas(p,x,1)/s).asinh(),(deltas(p,x,4)/s).asinh()),1)
        v=self.read(self.encode(z))
        return p+s*v if self.mode=='direct' else v.mean((1,2,3,4))

    def forward(self,x,bank,p):
        ctx,m,s=self.context(x,bank)
        return self.conditional(ctx,m,s,x,p)


def matched_power(reference,fake):
    fy=torch.fft.rfft(reference,dim=2);fp=torch.fft.rfft(fake,dim=2)
    mag=fp.abs()
    phase=torch.where(mag>1e-12,fp/mag.clamp_min(1e-12),torch.ones_like(fp))
    out=fy.abs()*phase
    out[:,:,0]=fy[:,:,0]
    return torch.fft.irfft(out,n=reference.shape[2],dim=2)


def direction(model,x,bank,c):
    with torch.enable_grad():
        p=c.detach().requires_grad_(True)
        score=model(x,bank,p);g=torch.autograd.grad(score.sum(),p)[0]
    return g.detach(),score.detach()
