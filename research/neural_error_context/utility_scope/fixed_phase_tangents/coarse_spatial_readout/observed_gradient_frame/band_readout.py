"""Fine-only neural correction with matched feature access."""

import torch
from torch.nn import functional as F

from hidden_resolution import ResolutionReadout, block_mean, detailed, grow


ARMS = {
    "joint": ("detail", "aligned"),
    "fine": ("fine", "aligned"),
    "fine_no_auxiliary": ("fine", "without_auxiliary"),
}


@torch.no_grad()
def features(record):
    q, a, s = detailed(record)
    x = q["aligned"]
    no_aux = x.clone()
    # Whole auxiliary, verified error magnitude and direction, and fine auxiliary fields.
    no_aux[:, 16:34] = 0
    no_aux[:, 44:48] = 0
    return dict(aligned=x, without_auxiliary=no_aux), a, s


class BandReadout(ResolutionReadout):
    def forward(self, query, anchor, scale, mode):
        if mode == "detail":
            return super().forward(query, anchor, scale, mode)
        if mode != "fine":
            raise ValueError(f"Unknown prediction band {mode}")
        current = self.spatial(query)
        state = self.temporal(current)
        heads = self.readout(torch.cat((current, state), 1))
        middle, fine = heads.split(2, dim=1)
        middle = grow(F.avg_pool3d(middle, (1, 2, 2)), 2)
        fine_mean = grow(F.avg_pool3d(fine, (1, 2, 2)), 2)
        detail = (middle - block_mean(middle)) + (fine - fine_mean)
        return anchor + grow(detail, 2) * scale, state
