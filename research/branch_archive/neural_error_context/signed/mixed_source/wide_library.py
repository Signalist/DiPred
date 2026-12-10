"""Larger history library limited to X; compare a learned convex field to a matched free field."""
import torch
from torch import nn
from field import MixedField
from operator_net import scale, support
from history import experts


class TenField(MixedField):
    def __init__(self, arm):
        super().__init__(arm)
        width = 23
        rank = 12
        inputs = 40 * 11 + 4  # X and ten forecast fields, two local offset/scale maps each.
        self.query = nn.Conv2d(inputs, rank, 1)
        self.encoder = nn.Sequential(
            nn.Conv2d(inputs + rank, width, 3, padding=1), nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1), nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1), nn.SiLU(),
        )
        self.out = nn.Conv2d(width, 40 * 11, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, q, h, e, spec, details=False):
        mu, sd = scale(x)
        with torch.no_grad(), torch.autocast('cuda', enabled=False):
            hist = experts(x.float(), 20)
        pool = torch.cat((torch.stack((q, h, e, spec), dim=2), hist), dim=2)
        query_inputs = torch.cat((
            ((x - mu) / sd).asinh().flatten(1, 2),
            ((pool - mu[:, :, None]) / sd[:, :, None]).asinh().flatten(1, 3),
            (mu[:, :, 0] / .1).asinh(), (sd[:, :, 0] / .02).log().clamp(-12, 8),
        ), dim=1)
        k, v = support(x, mu, sd, 'signed')
        shape = (len(x), k.size(1))
        keys = self.key(k.flatten(0, 1)).unflatten(0, shape)
        values = self.value(torch.cat((k, v), 2).flatten(0, 1)).unflatten(0, shape)
        query = self.query(query_inputs)
        weight = ((keys * query[:, None]).sum(2) / keys.size(2)**.5).softmax(1)
        state = (values * weight[:, :, None]).sum(1)
        out = self.out(self.encoder(torch.cat((query_inputs, state), 1))).float()
        out = out.reshape(len(x), 2, 20, 11, *x.shape[-2:])
        prior = out.new_tensor([0., 0., 0., 2., 0., 0., 0., 0., 0., 0.])
        mixing = (out[:, :, :, :10] + prior[None, None, None, :, None, None]).softmax(3)
        center = (mixing * pool.transpose(2, 3)).sum(3)
        correction = sd * out[:, :, :, 10]
        if self.arm == 'tenblend':
            correction = 0. * correction
        pred = center + correction
        return (pred, center, correction, mixing, state) if details else pred
