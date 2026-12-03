"""Predict patch coefficients on an 8 by 16 grid and retain a full complement."""
import torch
from torch import nn
from torch.nn import functional as F

from .full_residual import draw
from .signed_field_recurrence import UNIT

SIZE = 4
RANK = 4
ARMS = ("public_instant", "public_spatial", "conditional_instant", "conditional_spatial")


def patches(x):
    return F.pixel_unshuffle(x, SIZE)


def unpatch(x):
    return F.pixel_shuffle(x, SIZE)


def project(q, matrix):
    return q.transpose(-2,-1) @ matrix


class PatchCoefficients(nn.Module):
    """A is emitted in the orthonormal frame of Q from the start."""
    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.basis_kind, self.update = arm.split("_")
        self.encoder = nn.Sequential(nn.Conv3d(4,8,3,padding=1),nn.SiLU(),
                                     nn.Conv3d(8,7,3,padding=1),nn.SiLU())
        self.detail = nn.Conv2d(7,2,3,padding=1)
        self.basis = nn.Parameter(torch.linalg.qr(torch.randn(32,RANK)).Q)
        self.orientation = nn.Parameter(torch.zeros(4,RANK))
        self.innovation = nn.Conv2d(28,RANK,1)
        self.gate = nn.Conv2d(28,RANK,1)
        self.transport = nn.Conv2d(RANK,RANK,3,padding=1,bias=False)
        for head in (self.detail,self.innovation):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        nn.init.normal_(self.transport.weight,std=.03)
        assert sum(p.numel() for p in self.parameters())==3039

    def chart(self, history, raw):
        # Four moments per channel and within-patch pixel; pool over patch positions.
        fields = (history.mean(2), history[:,:,-1]-history[:,:,0], raw[:,:,0],
                  history.std(2,unbiased=False))
        moments = torch.stack([patches(v).mean((-2,-1)) for v in fields],-1)
        adaptation = moments @ self.orientation
        common = self.basis.expand(len(history),-1,-1)
        matrix = common + adaptation if self.basis_kind=="conditional" else common
        q, r = torch.linalg.qr(matrix, mode="reduced")
        sign = torch.where(r.diagonal(dim1=-2,dim2=-1)<0,-1.,1.)
        q = q*sign[:,None,:]
        # The public chart uses the same available moments to condition its coefficient drive.
        mix = project(q,adaptation) if self.basis_kind=="public" else None
        return q,mix

    def evolve(self, drive, gates, mode):
        state = drive[:,0]
        coefficients = [state]
        for j in range(1,drive.size(1)):
            if mode == "instant":
                previous = drive[:,j]
            elif mode == "spatial":
                previous = state
            else:
                raise ValueError(mode)
            state = drive[:,j] + gates[:,j]*(previous + self.transport(previous.tanh()))
            coefficients.append(state)
        return torch.stack(coefficients,1)

    def parts(self, history, raw, intervention=None):
        n,_,frames,height,width = history.shape
        q,mix = self.chart(history,raw)
        hidden = self.encoder(torch.cat((history,raw),1).contiguous(memory_format=torch.channels_last_3d))
        feat = hidden.transpose(1,2).reshape(n*frames,7,height,width)
        small = F.pixel_unshuffle(F.avg_pool2d(feat,2),2)
        side = patches(self.detail(feat)).flatten(2).reshape(n,frames,32,-1)
        q = q[:,None]
        complement = side - q @ project(q,side)
        drive = self.innovation(small).reshape(n,frames,RANK,height//SIZE,width//SIZE)
        if mix is not None:
            drive = drive + (mix[:,None] @ drive.flatten(3)).reshape_as(drive)
        gates = self.gate(small).reshape_as(drive).sigmoid()
        a = self.evolve(drive,gates,intervention or self.update)
        low_rank = q @ a.flatten(3)
        patch_field = low_rank + complement
        field = unpatch(patch_field.reshape(n*frames,32,height//SIZE,width//SIZE))
        return field.reshape(n,frames,2,height,width).transpose(1,2), q, a, complement

    def issue(self, native, context, history, t):
        raw = draw(native,history)
        h,b = ((v-native.mean)/native.std for v in (history,raw))
        field,_,_,_ = self.parts(h,b)
        return raw,UNIT*field,torch.zeros_like(raw)

    def prepare(self, prefix):
        return None
