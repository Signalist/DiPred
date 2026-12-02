"""Infer a nonlinear local increment law solely from observed pairs in the initial prefix."""
import torch
from torch import nn
import torch.nn.functional as F


class PrefixSupport(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.features=nn.Sequential(nn.Conv2d(8,16,3,padding=1),nn.SiLU(),nn.Conv2d(16,8,1),nn.Tanh())
        self.read=nn.Sequential(nn.Conv2d(6,width,3,stride=2,padding=1),nn.SiLU(),nn.Conv2d(width,width,1))
        nn.init.normal_(self.read[-1].weight,std=.01)
        nn.init.zeros_(self.read[-1].bias)

    def encode(self,older,old,now,mean):
        n,c,t,ny,nx=now.shape
        mean=mean.expand(-1,-1,t,-1,-1)
        local=torch.cat((now,now-old,old-older,mean),1).transpose(1,2).reshape(n*t,8,ny,nx)
        return self.features(local).reshape(n,t,8,ny,nx)

    @staticmethod
    def tiles(v):
        # Fit independently in 4x8 spatial regions using their 8x8 observed cells.
        n,t,c,ny,nx=v.shape
        return v.reshape(n,t,c,4,8,8,8).permute(0,3,5,1,4,6,2).reshape(n,32,t*64,c)

    @staticmethod
    def unpack(v,t):
        return v.reshape(len(v),4,8,t,8,8,-1).permute(0,3,6,1,4,2,5).reshape(len(v),t,-1,32,64)

    def fit_prefix(self,x,mu,scale,speed):
        z=(x-mu)/scale
        # Pairs span support times 2..15, with all three forward lags
        # ending within the 20 observed frames.
        end=16
        phi=self.encode(z[:,:,:end-2],z[:,:,1:end-1],z[:,:,2:end],mu/speed)
        target=torch.cat([z[:,:,2+k:end+k]-z[:,:,2:end] for k in (1,2,4)],1).transpose(1,2)
        u=self.tiles(phi)
        target=self.tiles(target)
        gram=u.transpose(-1,-2)@u
        reg=.08*gram.diagonal(dim1=-2,dim2=-1).mean(-1).clamp_min(1.)
        eye=torch.eye(8,device=x.device,dtype=x.dtype)
        return torch.linalg.solve(gram+reg[...,None,None]*eye,u.transpose(-1,-2)@target)

    def forward(self,operator,h,b,mu,scale,speed):
        # At each future lead, use its actual previous velocities. No auxiliary
        # physical trajectory is integrated. Predictions at leads +1,+2,+4 are
        # contrasted with values already issued by this single backbone call.
        history=torch.cat((h[:,:,-3:],b),2)
        z=(history-mu)/scale
        prev=z[:,:,2:22]
        design=self.tiles(self.encode(z[:,:,:20],z[:,:,1:21],prev,mu/speed))
        estimated=self.unpack(design@operator,20)
        base=(b-mu)/scale
        known=[]
        idx=torch.arange(20,device=b.device)
        for k in (1,2,4):
            ok=(idx+k-1<20)[None,:,None,None,None]
            actual=(base.index_select(2,(idx+k-1).clamp_max(19))-prev).transpose(1,2)
            known.append((actual,ok))
        fields=torch.cat([(a-estimated[:,:,2*j:2*j+2])*ok for j,(a,ok) in enumerate(known)],2)
        return self.read(fields.flatten(0,1))
