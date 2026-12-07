"""Read spatially resolved velocity-error directions without changing the first prediction."""

import torch
from torch import nn
from torch.nn import functional as F

from local_context_operator import SCALE
from private_state import features as private_features

MODES = ("detail_aligned", "detail_misplaced", "detail_motion")
PATCH = 4


def pack_detail(value):
    ordered = F.pixel_unshuffle(value.contiguous(), PATCH)
    packed = ordered.reshape(len(value), value.shape[1], PATCH**2, *ordered.shape[-2:])
    return packed - packed.mean(dim=2, keepdim=True)


def displaced(packed, salt):
    generator = torch.Generator().manual_seed(salt)
    n, _, patches, _, _ = packed.shape
    order = torch.rand(n, patches, generator=generator).argsort(dim=1).to(packed.device)
    return torch.gather(packed, 2, order[:, None, :, None, None].expand_as(packed))


def features(part, observed, first, point, rate, salt):
    basis, drive, local, seed, _, clock = private_features(part, observed, first, point, rate)
    actual = pack_detail(first)
    movement = pack_detail(observed[:, :, -1] - observed[:, :, -2])
    magnitude = movement.square().mean((1,2), keepdim=True).sqrt()
    target = actual.square().mean((1,2), keepdim=True).sqrt()
    movement = movement * (target / magnitude.clamp_min(1e-8))
    shuffled = displaced(actual, salt)
    past = pack_detail(observed[:, :, -1] - observed[:, :, -5])
    most_recent = pack_detail(observed[:, :, -1])
    h, w = seed.shape[-2:]
    past = torch.cat((most_recent.flatten(1,2), past.flatten(1,2)), dim=1)
    states = tuple((v.reshape(len(v),32,h,w) / SCALE).asinh() for v in (actual, shuffled, movement))
    return basis, drive, torch.cat((local, seed), dim=1), (past / SCALE).asinh(), *states, clock


def unfold_detail(value):
    n, _, t, h, w = value.shape
    blocks = value.transpose(1,2).reshape(n*t,2,PATCH**2,h,w)
    residual = (blocks - blocks.mean(dim=2, keepdim=True)).flatten(1,2)
    fine = F.pixel_shuffle(residual,PATCH)
    return fine.reshape(n,t,2,h*PATCH,w*PATCH).transpose(1,2)


class DetailState(nn.Module):
    def __init__(self):
        super().__init__()
        self.coefficients = nn.Parameter(torch.zeros(2,20,5))
        self.direct_features = nn.Sequential(nn.Conv3d(16,16,3,padding=1),nn.SiLU(),
                                              nn.Conv3d(16,16,(3,1,1),dilation=(4,1,1),padding=(4,0,0)),nn.SiLU())
        self.context = nn.Sequential(nn.Conv2d(74,16,1),nn.SiLU(),nn.Conv2d(16,12,3,padding=1),nn.SiLU())
        self.state = nn.Sequential(nn.Conv2d(44,16,1),nn.SiLU(),nn.Conv2d(16,12,3,padding=1),nn.SiLU())
        self.coarse = nn.Sequential(nn.Conv3d(28,12,1),nn.SiLU(),nn.Conv3d(12,2,1))
        self.fine = nn.Sequential(nn.Conv3d(40,16,1),nn.SiLU(),nn.Conv3d(16,32,1))
        for last in (self.coarse[-1],self.fine[-1]):
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)

    def forward(self,basis,drive,local,past,actual,shuffled,motion,rate,mode,*,erase=False):
        if mode=="detail_aligned":
            direction=actual
        elif mode=="detail_misplaced":
            direction=shuffled
        elif mode=="detail_motion":
            direction=motion
        else:
            raise ValueError(mode)
        if erase:
            direction=torch.zeros_like(direction)
        q=self.direct_features(drive)[:,:,1:]
        local_state=self.context(torch.cat((local,past),dim=1))
        spatial=self.state(torch.cat((local_state,direction),dim=1))
        common=torch.cat((q,local_state.unsqueeze(2).expand(-1,-1,19,-1,-1)),dim=1)
        coarse=self.coarse(common)
        fine=self.fine(torch.cat((common,spatial.unsqueeze(2).expand(-1,-1,19,-1,-1)),dim=1))
        high=unfold_detail(fine)*SCALE
        low=F.interpolate(coarse,size=(19,*basis.shape[-2:]),mode="trilinear",align_corners=True)*SCALE
        coeff=self.coefficients[rate-1,1:].transpose(1,2)
        direct=(basis[:,:,:,1:]*coeff[:,:,None,:,None,None]).sum(dim=1)
        full=F.pad(direct+low+high,(0,0,0,0,1,0))
        return full,spatial,high
