"""Conditional utility estimation over legal local directions; caller supplies no future."""
import torch
from torch import nn
from issue_basis import ROOT,UNIT


def tiles(x):
    # [N,K,2,20,32,64] -> [N,4,8,16,K,160]
    n,k=x.shape[:2]
    return x.reshape(n,k,2,4,5,8,4,16,4).permute(0,3,5,7,1,2,4,6,8).reshape(n,4,8,16,k,160)


def whole(x):
    n=x.shape[0]
    return x.reshape(n,4,8,16,2,5,4,4).permute(0,4,1,5,2,6,3,7).reshape(n,2,20,32,64)


def dirs(z,w):
    # z[-40:] = (v-b)/UNIT from the parent legal() contract.
    d=-z[:,-40:].reshape_as(w)*UNIT
    wm=w.mean(2,keepdim=True).expand_as(w)
    dm=d.mean(2,keepdim=True).expand_as(w)
    return torch.stack((wm,w-wm,dm,d-dm),1)


def dictionary(z,w):
    a=tiles(dirs(z,w))
    norm=a.square().mean(-1,keepdim=True).sqrt().clamp_min(1e-6)
    u=a/norm
    gram=u@u.transpose(-2,-1)/u.shape[-1]
    inv=torch.linalg.inv(gram+.05*torch.eye(4,device=z.device))
    return u,inv


def moments(e,w,u):
    return (u*tiles(((e-w)/UNIT)[:,None])).mean(-1)


def solve(u,inv,m):
    coeff=(inv@m.unsqueeze(-1)).squeeze(-1)
    return whole((coeff.unsqueeze(-1)*u).sum(-2))*UNIT


def pool_map(x):
    n=x.shape[0]
    return x.reshape(n,4,4,5,8,4,16,4).mean((3,5,7)).permute(0,2,3,4,1)


class UtilityNet(nn.Module):
    def __init__(self,arm,width=48):
        super().__init__()
        self.arm=arm
        self.input=nn.Conv2d(202,width,1)
        self.body=nn.Sequential(nn.SiLU(),nn.Conv2d(width,width,3,padding=1),nn.SiLU(),
                                nn.Conv2d(width,width,3,padding=1))
        self.out=nn.Conv2d(width,40 if arm=='direct' else 80,1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def read(self,z,w,s):
        x=torch.cat((z,(w/UNIT).flatten(1,2),(s/UNIT).clamp_min(1e-6).log().flatten(1,2)),1)
        a=self.input(x)
        return self.out(torch.nn.functional.silu(a+self.body(a)))

    def forward(self,z,w,s):
        value=self.read(z,w,s)
        if self.arm=='direct':
            return w+value.reshape_as(w)*UNIT,None
        u,inv=dictionary(z,w)
        m=pool_map(value)
        return w+solve(u,inv,m),m


def restore(arm,seed=42):
    model=UtilityNet(arm).cuda().eval()
    state=torch.load(ROOT/f'utility_{arm}_{seed}_best.pt',map_location='cuda')
    model.load_state_dict(state['weights'])
    return model
