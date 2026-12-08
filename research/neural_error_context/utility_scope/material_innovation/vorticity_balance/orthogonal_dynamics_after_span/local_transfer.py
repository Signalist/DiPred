"""Route each learned link increment between two adjacent physical frames."""

from dataclasses import dataclass

import torch

from intersection import Geometry, field, orthogonal, patches


@torch.no_grad()
def paired_bases(geometry):
    earlier = geometry.bases[:, :, :-1]
    later = geometry.bases[:, :, 1:]
    basis = earlier
    for axis in later.unbind(3):
        remaining = orthogonal(orthogonal(axis, basis), basis)
        length = remaining.norm(dim=-1, keepdim=True)
        remaining = torch.where(length > 1e-10, remaining/length.clamp_min(1e-10), 0)
        basis = torch.cat((basis, remaining.unsqueeze(3)), dim=3)
    return basis


def divergence(links):
    boundary = torch.zeros_like(links[:, :, :1])
    return torch.cat((links, boundary), dim=2)-torch.cat((boundary, links), dim=2)


@dataclass
class LinkProjector:
    whole: Geometry
    pair: torch.Tensor = None

    @property
    def bases(self):
        return self.whole.bases

    def project(self, proposal, ids, mean_free=True):
        if not mean_free:
            raise ValueError("Adjacent links already conserve the window-mean increment.")
        local = patches(proposal).double()
        link = (local[:, :, 1:]+local[:, :, :-1])/2
        if self.pair is None:
            return self.whole.project(field(divergence(link), proposal), ids)
        link = orthogonal(link, self.pair[ids])
        return field(divergence(link), proposal)
