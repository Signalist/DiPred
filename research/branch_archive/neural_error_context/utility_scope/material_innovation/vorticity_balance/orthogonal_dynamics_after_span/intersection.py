"""Project local increments onto both forecast-orthogonal and zero-mean subspaces."""

from dataclasses import dataclass

import torch

SIDE = 4
WIDTH = 32


def patches(field):
    n, _, t, h, w = field.shape
    return field.reshape(n, 2, t, h//SIDE, SIDE, w//SIDE, SIDE).permute(
        0, 3, 5, 2, 1, 4, 6).reshape(n, (h//SIDE)*(w//SIDE), t, WIDTH)


def field(values, other):
    n, _, t, h, w = other.shape
    return values.reshape(n, h//SIDE, w//SIDE, t, 2, SIDE, SIDE).permute(
        0, 4, 3, 1, 5, 2, 6).reshape_as(other).to(other)


def unit(vector):
    strength = vector.square().sum(-1, keepdim=True)
    return torch.where(strength > SIDE**2*1e-12, vector/strength.clamp_min(SIDE**2*1e-12).sqrt(), 0)


def orthogonal(vector, basis):
    coefficient = torch.einsum("bptd,bptkd->bptk", vector, basis)
    return vector-torch.einsum("bptk,bptkd->bptd", coefficient, basis)


@dataclass
class Geometry:
    bases: torch.Tensor
    inverse: torch.Tensor

    def project(self, output, ids, mean_free=True):
        basis = self.bases[ids]
        z = orthogonal(patches(output).double(), basis)
        if mean_free:
            multiplier = torch.einsum("bpde,bpe->bpd", self.inverse[ids], z.mean(2))
            correction = orthogonal(multiplier.unsqueeze(2).expand_as(z), basis)
            z = z-correction
        return field(z, output)


@torch.no_grad()
def geometry(d1, d2):
    values, inverses = [], []
    eye = torch.eye(WIDTH, dtype=torch.float64, device=d1.device)
    for a, b in zip(d1.split(8), d2.split(8)):
        u = unit(patches(a).double())
        z = patches(b).double()
        v = unit(z-(z*u).sum(-1, keepdim=True)*u)
        basis = torch.stack((u, v), dim=3)
        mean = eye-torch.einsum("bptkd,bptke->bpde", basis, basis)/a.shape[2]
        eigen, directions = torch.linalg.eigh(mean)
        magnitude = torch.where(eigen > 1e-10, eigen.clamp_min(1e-10).reciprocal(), 0)
        inverse = (directions*magnitude.unsqueeze(-2)) @ directions.mT
        values.append(basis)
        inverses.append(inverse)
    return Geometry(torch.cat(values), torch.cat(inverses))


def defect(output, basis):
    """Return velocity-scale defects in the frame mean and local forecast directions."""
    inner = torch.einsum("bptd,bptkd->bptk", patches(output).double(), basis)
    return float(output.mean(2).abs().amax()), float(inner.abs().amax())


@torch.no_grad()
def audit(projector, x):
    i = torch.arange(len(x), device=x.device)
    z = projector.project(x, i)
    if x.dtype == torch.float64:
        bounds = (2e-10, 2e-10)
    else:
        bounds = (2e-7, 2e-7)
    m, n = defect(z, projector.bases[i])
    assert m < bounds[0] and n < bounds[1], (m, n)
    again = projector.project(z, i)
    torch.testing.assert_close(again, z, rtol=3e-5, atol=bounds[0])
    assert (z.square().sum() <= x.square().sum()+bounds[0])
    return m, n
