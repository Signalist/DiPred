"""Variable-length legal observation context for a matched spatial correction."""

import torch
from torch import nn
from torch.nn import functional as F

from sequence_model import ResidualState, UNIT, WIDTH, differences, low

CONTEXTS = {
    1: {"dense_short": (9, 1), "sparse_short": (9, 2), "dense_long": (19, 1),
        "sparse_long": (19, 2), "full": (20, 1)},
    2: {"sparse_short": (5, 1), "sparse_long": (10, 1), "full": (20, 1)},
}
ARMS = ("native_recurrent", "native_parallel", "history_recurrent")


def indices(rate, context):
    size, step = CONTEXTS[rate][context]
    return range(20-size, 20, step)


def time_plane(time, like):
    return time[None,None,:,None,None].expand(len(like),1,-1,*like.shape[-2:])


def observed_tokens(x, rate, context):
    visible = list(indices(rate, context))
    actual = low(x[:, :, visible])
    last = actual[:,:,-1:]
    elapsed = x.new_tensor(visible).sub(19).mul(rate)
    gap = torch.cat((elapsed.new_zeros(1), elapsed.diff()))
    seen_before = gap.gt(0)
    drift = differences(actual, actual[:,:,:1]) / gap.clamp_min(1)[None,None,:,None,None]
    return torch.cat((((actual-last)/UNIT).asinh(), (drift/UNIT).asinh(),
                      (last/UNIT).asinh().expand_as(actual), time_plane(elapsed/20, actual),
                      time_plane(gap/2, actual), time_plane(seen_before.to(x.dtype), actual)), dim=1)


def future_tokens(x, center, query, rate):
    now = low(x[:,:,-1:])
    center, query = low(center), low(query)
    dx = differences(center, now)
    relative = torch.cat((center-now, query-center, dx, differences(query,now)-dx), dim=1)
    lead = torch.arange(1,21,dtype=x.dtype,device=x.device).mul(rate/20)
    return torch.cat(((relative/UNIT).asinh(), time_plane(lead,center)),dim=1)


class ObservedEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.field = nn.Conv3d(9, WIDTH, (1,3,3), padding=(0,1,1))
        self.scores = nn.Conv3d(WIDTH,4,1)
        self.output = nn.Conv2d(4*WIDTH,WIDTH,1)

    def forward(self, tokens):
        frames = F.silu(self.field(tokens))
        weights = self.scores(frames).softmax(dim=2)
        pooled = torch.einsum("bqthw,bcthw->bqchw", weights, frames)
        return self.output(pooled.flatten(1,2))


class ContextCorrection(ResidualState):
    def __init__(self):
        super().__init__()
        self.history = ObservedEncoder()

    def forward(self, observed, future, arm):
        mode = "parallel" if arm == "native_parallel" else "native_k4"
        return super().forward(observed, future, mode)
