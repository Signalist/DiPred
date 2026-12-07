"""Represent and calibrate a signed local response from observed short forecasts."""

import torch
from torch import nn
from torch.nn import functional as F

from prepare_prefix_direction import CUTS, UNIT, common_observed, observed_examples

ARMS = ("response_signed", "response_unsigned", "response_mismatched", "response_raw",
        "response_scale", "response_free")


def coarse(x):
    return F.avg_pool3d(x, (1, 4, 4))


def rotate(x):
    return torch.stack((-x[:, 1], x[:, 0]), dim=1)


@torch.inference_mode()
def support_fields(model, x, rates):
    common = common_observed(x, rates)
    p, y, last = [
        torch.cat(seq, dim=2) for seq in zip(*(observed_examples(model, common, cut) for cut in CUTS))
    ]
    issued, observed = (p-last)/UNIT, (y-last)/UNIT
    error = observed-issued
    # Roll only the two lead times inside each cut and retain the error magnitude at every site.
    wrong = error.unflatten(2,(-1, 2)).flip(3).flatten(2, 3)
    wanted = error.norm(dim=1, keepdim=True)
    wrong = wrong * (wanted / wrong.norm(dim=1, keepdim=True).clamp_min(1e-12))
    # A zero comparison vector falls back to an orthogonal direction with the original norm.
    wrong = torch.where(wrong.norm(dim=1, keepdim=True)>0, wrong, rotate(error))
    torch.testing.assert_close(wrong.norm(dim=1), wanted[:, 0], rtol=3e-6, atol=1e-6)
    q = torch.cat((issued, observed), dim=1).asinh()
    timing = error.new_tensor([1,2] * len(CUTS))[None,None,:,None,None].expand_as(error[:,:1]) / 2
    cut = error.new_tensor(CUTS).repeat_interleave(2)[None,None,:,None,None].expand_as(timing) / 10
    q = torch.cat((q, timing, cut), dim=1)
    activity = torch.cat((issued.square(), error.square()), dim=1).asinh()

    def pair(e):
        # Four signed entries of error × issued-increment, per lead and location.
        return (e.unsqueeze(2) * issued.unsqueeze(1)).flatten(1, 2)

    cross = pair(error)
    support = {
        "response_signed": cross.asinh(),
        "response_unsigned": cross.abs().asinh(),
        "response_mismatched": pair(wrong).asinh(),
        "response_raw": activity,
        "response_scale": cross.asinh(),
        "response_free": cross.asinh(),
    }
    return {key:torch.cat((q, value), dim=1) for key,value in support.items()}, (p,y,last,common)


def live_fields(x, rate, anchor, native, full, state):
    r = coarse(anchor)
    last = coarse(x[:, :, -1:])
    common = common_observed(x, rate)
    now = coarse(common[:, :, -1:]-common[:, :, -2:-1]).expand_as(r)
    anomaly = coarse(common[:, :, -1:]-common.mean(dim=2, keepdim=True)).expand_as(r)
    features = ((r-last), coarse(native-anchor), coarse(full), coarse(state), now, anomaly)
    t = torch.arange(1,21,device=x.device,dtype=x.dtype)[None,None,:,None,None].expand_as(r[:, :1])
    clock = rate[:,None,None,None,None].expand_as(t)
    return torch.cat(tuple((v/UNIT).asinh() for v in features)+(t*clock/40,clock/2), dim=1)


class DirectionReadout(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Sequential(nn.Conv3d(14, 12, 3,padding=1),nn.SiLU(),
                                   nn.Conv3d(12, 12,(3,1,1),padding=(2,0,0),dilation=(2,1,1)),nn.SiLU())
        self.support = nn.Sequential(nn.Conv3d(10, 12, (1,3,3),padding=(0,1,1)),nn.SiLU(),
                                     nn.Conv3d(12, 16, 1))
        self.key = nn.Conv3d(12, 4, 1)
        self.readout = nn.Sequential(nn.Conv3d(24, 12, 1),nn.SiLU(),nn.Conv3d(12, 3, 1))
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def forward(self, query, support, direction, mode):
        q = self.query(query)
        key, value = self.support(support).split((4,12),dim=1)
        weight = torch.einsum("ncthw,ncshw->ntshw",self.key(q),key) * .5
        state = torch.einsum("ntshw,ncshw->ncthw",weight.softmax(2),value)
        coefficients = self.readout(torch.cat((q,state),dim=1))
        coefficients = 2. * F.interpolate(coefficients, size=direction.shape[2:], mode="trilinear",
                                           align_corners=False).tanh()
        amplitude, second, shift = coefficients.split(1,dim=1)
        clock = query[:, -2:-1, :, :1, :1]
        if mode == "response_scale":
            delta = (amplitude + second*clock + shift*clock.square())*direction
        elif mode == "response_free":
            local = direction.square().sum(1,keepdim=True).sqrt()
            delta = (torch.cat((amplitude,second), dim=1)*local + shift*direction)
        else:
            delta = (amplitude + second*clock)*direction + shift*rotate(direction)
        return delta, state, coefficients
