"""Condition local utility of fitted or constant-velocity temporal defects."""
import torch
from torch import nn
from dynamics import defects,restore_evolution
from issue_basis import ROOT,UNIT
from utility_net import UtilityNet,dirs,tiles,whole,solve,moments


def defect_directions(z,w,defect):
    # Summing increment errors along the issued path yields a candidate displacement.
    return torch.cat((dirs(z,w),defect[:,None],defect.cumsum(2)[:,None]),1)


def defect_dictionary(z,w,d):
    a=tiles(defect_directions(z,w,d))
    u=a/a.square().mean(-1,keepdim=True).sqrt().clamp_min(1e-6)
    gram=u@u.transpose(-2,-1)/u.shape[-1]
    inv=torch.linalg.inv(gram+.05*torch.eye(u.shape[-2],device=z.device))
    return u,inv


def pool(x):
    n=x.shape[0]
    return x.reshape(n,6,4,5,8,4,16,4).mean((3,5,7)).permute(0,2,3,4,1)


class DefectNet(UtilityNet):
    def __init__(self,arm,width=48):
        super().__init__('direct' if arm.endswith('direct') else 'mixmse',width)
        self.arm=arm
        self.input=nn.Conv2d(282,width,1)
        self.out=nn.Conv2d(width,40 if arm.endswith('direct') else 120,1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self,z,w,s,d):
        feats=torch.cat((z,(w/UNIT).flatten(1,2),(s/UNIT).clamp_min(1e-6).log().flatten(1,2),
                         (d/UNIT).asinh().flatten(1,2),(d.cumsum(2)/UNIT).asinh().flatten(1,2)),1)
        a=self.input(feats)
        v=self.out(torch.nn.functional.silu(a+self.body(a)))
        if self.arm.endswith('direct'):return w+v.reshape_as(w)*UNIT,None
        u,inv=defect_dictionary(z,w,d)
        m=pool(v)
        return w+solve(u,inv,m),m


def load_defect_net(arm,seed=42):
    model=DefectNet(arm).cuda().eval()
    ck=torch.load(ROOT/f'utility_{arm}_{seed}_best.pt')
    model.load_state_dict(ck['weights'])
    return model
