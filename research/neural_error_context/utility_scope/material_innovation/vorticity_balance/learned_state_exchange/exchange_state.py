"""Neural residual state with a shared directed edge update on a finite grid."""

import torch
from torch import nn
from torch.nn import functional as F

from driven_state import DrivenState, WIDTH
from edge_state import expand
from episode_model import UNIT

ARMS = ("exchange_recurrent", "same_sign_recurrent", "exchange_parallel", "exchange_motion")


def edge_update(horizontal, vertical, conservative):
    """Accumulate one contribution at each side of every internal edge."""
    x = horizontal[..., :-1]
    y = vertical[..., :-1, :]
    arriving = F.pad(x, (1, 0, 0, 0)) + F.pad(y, (0, 0, 1, 0))
    leaving = F.pad(x, (0, 1, 0, 0)) + F.pad(y, (0, 0, 0, 1))
    return .25 * (arriving - leaving if conservative else arriving + leaving)


class ExchangeState(DrivenState):
    def __init__(self):
        super().__init__()
        self.transition = nn.Conv2d(2 * WIDTH, 4 * WIDTH, 3, padding=1)

    def exchange(self, memory, drive, conservative):
        source, gate, horizontal, vertical = self.transition(torch.cat((memory, drive), 1)).chunk(4, 1)
        gate = gate.sigmoid()
        moved = edge_update(horizontal.tanh(), vertical.tanh(), conservative)
        return (1 - gate) * memory + gate * source.tanh() + moved, gate, moved

    def forward(self, data, ids, arm):
        mode = "motion_recurrent" if arm == "exchange_motion" else "driven_recurrent"
        drive, prefix, seed = self.condition(data, ids, mode)
        if arm == "exchange_parallel":
            n, c, t, h, w = drive.shape
            previous, forced = (z.transpose(1, 2).reshape(n * t, c, h, w) for z in (prefix, drive))
            updates = self.exchange(previous, forced, True)
            state, gate, moved = (z.reshape(n, t, c, h, w).transpose(1, 2) for z in updates)
        else:
            memory = seed
            updates = []
            for current in drive.unbind(2):
                step = self.exchange(memory, current, arm != "same_sign_recurrent")
                updates.append(step)
                memory = step[0]
            state, gate, moved = (torch.stack(z, 2) for z in zip(*updates))
        delta = UNIT * expand(self.decoder(torch.cat((drive, state), 1)))
        return data.anchor[ids] + delta, delta, state, gate, moved
