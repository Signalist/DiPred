"""Use legal modal coordinates and a recurrent state for a learned dynamic residual."""

import torch
from torch import nn

from dense_hindcast import DenseHead, design
from space_time import FAMILIES, modes, restore


ARMS = ("native_temporal","history_temporal","displaced_temporal","native_amplitude")
ANCHORS = ("strong_history","ordinary")
MODE_FOR = dict(native_temporal="native",history_temporal="history",
                displaced_temporal="displaced",native_amplitude="native")


@torch.no_grad()
def spaces(x,h,q):
    basis,_ = modes(h,x,q)
    assert set(basis)==set(FAMILIES)
    return {k:v.float() for k,v in basis.items()}


def coordinates(field,unit):
    n = len(field)
    parts = field.reshape(n,2,field.shape[2],4,8,4,16).permute(0,3,5,2,1,4,6).flatten(4)
    return parts@unit.transpose(-2,-1)


def center(value):
    return value-value.mean(2,keepdim=True)


class ModalCorrector(nn.Module):
    def __init__(self,scale,arm,width=14):
        super().__init__()
        self.scale,self.arm = scale,arm
        self.point = DenseHead(width)
        self.alternate = nn.Conv3d(2,12,1,bias=False)
        self.observer = nn.GRU(4,width,batch_first=True)
        self.decoder = nn.GRU(17,width,batch_first=True)
        self.output = nn.Linear(width,4)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self,x,h,c,q,error,bases,use=ANCHORS):
        n,count = len(x),len(use)
        a = MODE_FOR[self.arm]
        centre = dict(zip(ANCHORS,(h,c)))
        other = dict(zip(ANCHORS,(c,h)))
        origin = torch.cat([centre[k] for k in use])
        alternative = torch.cat([other[k] for k in use])
        observed = torch.cat([x]*count)
        native = torch.cat([q]*count)
        pair = torch.cat([bases[a]]*count)
        tag = torch.cat([q.new_full((n,),ANCHORS.index(k)) for k in use])
        v,obs,unit = design(observed,native,origin,tag,torch.cat([error]*count))
        extra = self.alternate(((alternative-origin)/unit).asinh())
        delta,state = self.point(v+extra,obs,self.scale,return_state=True)

        obscoef = coordinates(observed,pair).float()
        last = obscoef[...,-1:,:]
        known = (obscoef-last).reshape(-1,20,4)
        _,initial = self.observer((known/(16*self.scale)).asinh())
        p = coordinates(origin,pair).float()
        q = coordinates(native,pair).float()
        h = coordinates(alternative,pair).float()
        gp = (p-last,p-torch.cat((last,p[...,:-1,:]),dim=-2),q-p,h-p)
        time = torch.linspace(.05,1,20,device=x.device).reshape(1,1,1,20,1).expand(*p.shape[:-1],1)
        tokens = torch.cat((*(z.div(16*self.scale).asinh() for z in gp),time),dim=-1)
        hidden,_ = self.decoder(tokens.reshape(-1,20,17),initial)
        modal = self.output(hidden).reshape_as(p).float()
        if self.arm=="native_amplitude":
            modal = modal.mean(-2,keepdim=True)*(p-p.mean(-2,keepdim=True))
        else:
            modal = (modal-modal.mean(-2,keepdim=True))*(16*self.scale)
        dynamic = center(restore(modal@pair))
        free = center(delta)
        fields = dict(zip(use,(origin+dynamic+free).split(n)))
        return fields,dict(zip(use,dynamic.split(n))),state
