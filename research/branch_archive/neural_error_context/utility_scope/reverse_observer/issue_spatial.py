"""Issue a complete physical 20-frame point forecast from one measured history."""
import argparse
import numpy as np
import torch

from issue_reverse import ReverseIssue
from issued import HERE, Library
from spatial_cycle import SpatialRepair, center_net, residual_image
from train_repair import load_reverse
from fit_state import device
from issue import Issue


class SpatialIssue(ReverseIssue):
    def __init__(self, arm='signed', seed=42, steps=1200):
        device()
        self.arm = arm
        saved = torch.load(HERE / f'spatial_{arm}_{seed}_{steps}.pt', map_location='cpu')
        assert (saved['arm'], saved['seed'], saved['budget']) == (arm, seed, steps)
        self.n = SpatialRepair(arm).cuda().eval().requires_grad_(False)
        self.n.load_state_dict(saved['weights'])
        self.center = center_net(arm)
        self.observer = None if arm in ('drift', 'none') else load_reverse('expanded')
        self.library = Library(arm == 'history')
        self.native = None if arm == 'history' else Issue('strong')

    @torch.no_grad()
    def from_fields(self, x, fields):
        if self.arm == 'none':
            aux = x.new_zeros(len(x), 5, 32, 32, 64)
        else:
            mode = self.arm if self.arm in ('drift', 'history') else 'signed'
            aux = residual_image(x, fields, self.observer, mode)
        return self.n(x, fields, aux, self.center(x, fields))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('history')
    p.add_argument('forecast')
    p.add_argument('--arm', choices=['signed','absolute','mismatch','none','history','drift'], default='signed')
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    x = torch.as_tensor(np.load(args.history, allow_pickle=False), device='cuda', dtype=torch.float32)
    np.save(args.forecast, SpatialIssue(args.arm, args.seed)(x).cpu().numpy())
