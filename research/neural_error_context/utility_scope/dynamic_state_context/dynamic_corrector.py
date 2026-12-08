"""Matched spatial state updates for a fixed physical receiver forecast."""

from context_data import SIGNED

from dataclasses import dataclass
import hashlib
from itertools import permutations

import torch
from torch import nn
from torch.nn import functional as F

from fit_crossfit import POINT, thaw
from phase_corrector import predict
from phase_regime_data import pool
from strict_motion import motion_only

ARMS = ("parallel","state1","state4","state4_shuffled")
WIDTH = 12
RECEIVER_SEED = 42
RECEIVER_PATH = POINT/str(RECEIVER_SEED)/SIGNED
DERANGEMENTS = tuple(p for p in permutations(range(4)) if all(i!=j for i,j in enumerate(p)))


@dataclass
class DynamicInput:
    issued: torch.Tensor
    base: torch.Tensor
    support: torch.Tensor
    shuffled: torch.Tensor
    scale: torch.Tensor


@torch.no_grad()
def package(rows,legal,anchor):
    assert "y" not in legal
    original = motion_only(legal,rows,anchor)
    model = thaw(RECEIVER_PATH,original)
    base = predict(model,original,SIGNED).clone()
    residual = (pool(base-original.anchor)/original.scale).asinh()
    issued = torch.cat((original.shared,original.phase[SIGNED],residual),dim=1)
    e = pool(legal["error"].cuda())
    e = ((e-e.mean(2,keepdim=True))/original.scale).asinh()
    # Case-specific reassignment uses only the observed physical velocity.
    past = legal["x"].detach().cpu().contiguous().numpy()
    keys = [int.from_bytes(hashlib.sha256(a.tobytes()).digest()[:8],"little") for a in past]
    order = torch.as_tensor([DERANGEMENTS[k%len(DERANGEMENTS)] for k in keys],device=e.device)
    index = order[:,None,:,None,None].expand_as(e)
    shuf = e.gather(2,index)
    torch.testing.assert_close(shuf.sort(2).values,e.sort(2).values,rtol=0,atol=0)
    return DynamicInput(issued,base,e,shuf,original.scale)


class DynamicState(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv3d(width,WIDTH,3,padding=1),nn.SiLU(),
                                  nn.Conv3d(WIDTH,WIDTH,(3,1,1),padding=(1,0,0)),nn.SiLU())
        self.context = nn.Sequential(nn.Conv2d(8,WIDTH,3,padding=1),nn.SiLU())
        self.init = nn.Conv2d(2*WIDTH,WIDTH,1)
        self.guide = nn.Conv3d(2*WIDTH,WIDTH,1)
        self.query = nn.Conv3d(WIDTH,WIDTH,1)
        self.key_value = nn.Conv2d(WIDTH,2*WIDTH,1)
        self.cell = nn.Conv2d(2*WIDTH,2*WIDTH,3,padding=1)
        self.head = nn.Conv3d(2*WIDTH,8,1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def transition(self,guide,action):
        gate,proposal = self.cell(torch.cat((guide,action),dim=1)).chunk(2,dim=1)
        gate = gate.sigmoid()
        return gate*proposal.tanh()+(1-gate)*guide

    def project(self,guide):
        n,c,t,h,w = guide.shape
        tokens = guide.transpose(1,2).reshape(n*t,c,h,w)
        k,v = self.key_value(tokens).reshape(n,t,2*c,h,w).transpose(1,2).chunk(2,dim=1)
        return k,v

    def parallel(self,guide,query,direct_key,direct_value,start_key,start_value):
        t = guide.shape[2]
        key = torch.cat((start_key[:,:,None],direct_key),dim=2)
        value = torch.cat((start_value[:,:,None],direct_value),dim=2)
        logits = torch.einsum("ncthw,ncshw->ntshw",query,key)/WIDTH**.5
        i = torch.arange(t,device=guide.device)
        prefix = torch.cat((torch.ones((t,1),device=i.device,dtype=torch.bool),i[:,None]>=i[None,:]),dim=1)
        attention = logits.masked_fill(~prefix[None,:,:,None,None],-torch.inf).softmax(dim=2)
        memory = torch.einsum("ntshw,ncshw->ncthw",attention,value)
        n,c,t,h,w = guide.shape
        g,m = (q.transpose(1,2).reshape(n*t,c,h,w) for q in (guide,memory))
        out = self.transition(g,m).reshape(n,t,c,h,w).transpose(1,2)
        return out

    def recurrent(self,guide,query,direct_key,direct_value,start_key,start_value,lag):
        trajectory = []
        keys,values = [],[]
        current_keys = direct_key.unbind(dim=2)
        current_values = direct_value.unbind(dim=2)
        for j,(g,q) in enumerate(zip(guide.unbind(2),query.unbind(2))):
            k = torch.stack((start_key,*keys[-lag:],current_keys[j]),dim=2)
            v = torch.stack((start_value,*values[-lag:],current_values[j]),dim=2)
            logits = (q[:,:,None]*k).sum(1,keepdim=True)/WIDTH**.5
            extent = (logits.softmax(2)*v).sum(2)
            state = self.transition(g,extent)
            trajectory.append(state)
            key,value = self.key_value(state).chunk(2,dim=1)
            keys.append(key)
            values.append(value)
        return torch.stack(trajectory,dim=2)

    def forward(self,pack,index,arm):
        stream = self.stem(pack.issued[index])
        support = pack.shuffled if arm=="state4_shuffled" else pack.support
        context = self.context(support[index].flatten(1,2))
        start = self.init(torch.cat((stream[:,:,0],context),dim=1)).tanh()
        guide = self.guide(torch.cat((stream,context[:,:,None].expand_as(stream)),dim=1))
        query = self.query(stream)
        dk,dv = self.project(guide)
        sk,sv = self.key_value(start).chunk(2,dim=1)
        if arm=="parallel":
            state = self.parallel(guide,query,dk,dv,sk,sv)
        else:
            lag = 1 if arm=="state1" else 4
            state = self.recurrent(guide,query,dk,dv,sk,sv,lag)
        dx = self.head(torch.cat((state,stream),dim=1))
        n,c,t,h,w = dx.shape
        subpixels = F.pixel_shuffle(dx.transpose(1,2).reshape(n*t,c,h,w),2)
        dims = pack.base.shape[-2:]
        full = F.interpolate(subpixels,size=dims,mode="bilinear",align_corners=False)
        motion = full.reshape(n,t,2,*dims).transpose(1,2)*pack.scale[index]
        delta = motion-motion.mean(2,keepdim=True)
        return pack.base[index]+delta,delta,state,stream


@torch.inference_mode()
def forecast(model,pack,arm):
    idx = torch.arange(len(pack.base),device=pack.base.device)
    return torch.cat([model(pack,i,arm)[0].cpu() for i in idx.split(8)])


def restore(path,pack):
    net = DynamicState(pack.issued.shape[1]).cuda()
    net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    return net.eval()
