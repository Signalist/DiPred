"""Issue one 20-frame physical forecast from twenty observed frames."""
import argparse
import numpy as np
import torch
from fit_state import device, restored, WEIGHTS
from state_data import Native, acquire, unpack, UNIT
from common import legal
from context_net import saved


class Forecast:
    def __init__(self, arm='strong', task='mean', seed=42):
        device()
        self.arm = arm
        self.native = Native()
        self.direct = restored('direct_long', 42)
        self.stats = torch.load(WEIGHTS/'normalization.pt', map_location='cuda')
        self.model = None if arm in ('native', 'strong') else saved(task, arm, seed)

    @torch.inference_mode()
    def issue(self, x):
        if x.ndim != 5 or tuple(x.shape[1:]) != (2,20,32,64):
            raise ValueError('Expected [batch,2,20,32,64] physical velocity')
        b, features, _, n = acquire(self.native, x.contiguous())
        assert n == 4 * len(x)
        if self.arm == 'native':
            return b
        norm = (features - self.stats['mean']) / self.stats['scale']
        v = b + UNIT * unpack(self.direct(norm)[0])
        return v if self.model is None else v + self.model(legal(x,b,v))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('input')
    parser.add_argument('output')
    parser.add_argument('--arm', choices=['native','strong','L','Lwide','G'], default='strong')
    parser.add_argument('--task', choices=['mean','extended'], default='mean')
    args = parser.parse_args()
    if args.task == 'extended' and args.arm not in ('Lwide','G'):
        parser.error('--task extended requires --arm Lwide or G')
    x = torch.as_tensor(np.load(args.input, allow_pickle=False), device='cuda', dtype=torch.float32)
    pred = Forecast(args.arm, args.task).issue(x[None] if x.ndim == 4 else x).cpu().numpy()
    np.save(args.output, pred[0] if x.ndim == 4 else pred)
