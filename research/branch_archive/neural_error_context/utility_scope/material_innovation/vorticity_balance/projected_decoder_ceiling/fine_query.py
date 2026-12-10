"""Construct equal-parameter projected readouts with matched fine-grid queries."""

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from episode_model import UNIT, basis_context
from residual_coordinates import previous_clock

ARMS = ("fine_interpolated", "fine_actual", "fine_coarse_native")


def pool(x):
    return F.avg_pool3d(x, (1, 2, 2))


def lift(q, size):
    return F.interpolate(q, size=size, mode="trilinear", align_corners=False)


@dataclass
class FineQuery:
    data: object
    query: torch.Tensor
    support: torch.Tensor

    def __len__(self):
        return len(self.data)

    @property
    def native(self):
        return self.data.native

    @property
    def centers(self):
        return self.data.centers

    def reading(self, ids, center, arm):
        assert torch.as_tensor(center).eq(0).all()
        return (self.query[ids], self.support[ids], self.data.rates[ids],
                self.data.centers[ids, 0], self.data.direction[ids])


@torch.no_grad()
def design(data, verify=False):
    indices = torch.arange(len(data), device=data.native.device)
    original, support, rates, anchor, direction = data.reading(indices, 0, "pooled_free")
    v = pool(anchor)
    dist = pool(torch.cat((data.native-anchor, data.history-anchor, direction), dim=1))
    diff = v - previous_clock(v, rates)
    fine = torch.cat((basis_context(pool(data.past), v, data.elapsed),
                      (dist/UNIT).asinh(), (diff/UNIT).asinh()), dim=1)
    control = lift(original, fine.shape[-3:])
    fine_support = F.interpolate(support, size=fine.shape[-2:], mode="bilinear", align_corners=False)
    lower = torch.cat((fine[:, :12], control[:, 12:14], fine[:, 14:]), dim=1)
    if verify:
        assert fine.shape[1:] == (20, 20, 16, 32)
        assert fine.shape == control.shape == lower.shape
        assert fine_support.shape[1:] == (18, 16, 32)
        assert torch.equal(lower[:, :12], fine[:, :12]) and torch.equal(lower[:, 14:], fine[:, 14:])
        assert torch.equal(lower[:, 12:14], control[:, 12:14])
        assert not torch.equal(lower[:, 12:14], fine[:, 12:14])
    return {arm: FineQuery(data, query, fine_support) for arm, query in zip(ARMS, (control, fine, lower))}
