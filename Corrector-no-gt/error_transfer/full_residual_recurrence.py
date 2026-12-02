"""Input-conditioned damped rotations of a spatial residual state within a physical window."""
import torch
from torch import nn


def scan(transition, drive, initial):
    """Solve s[j] = A[j] s[j-1] + u[j] by associative composition."""
    offset = 1
    while offset < drive.size(1):
        drive = torch.cat((drive[:, :offset], drive[:, offset:] +
                           transition[:, offset:] * drive[:, :-offset]), 1)
        transition = torch.cat((transition[:, :offset],
                                transition[:, offset:] * transition[:, :-offset]), 1)
        offset *= 2
    return drive + transition * initial[:, None]


class ErrorRecurrence(nn.Module):
    def __init__(self, width, ordered):
        super().__init__()
        if width % 2:
            raise ValueError("rotation states require an even number of real channels")
        self.ordered = ordered
        self.initial = nn.Conv2d(width, width, 1)
        self.update = nn.Conv2d(width, 2 * width, 3, padding=1)
        self.read = nn.Conv2d(width, width, 1)
        nn.init.normal_(self.read.weight, std=0.03)
        nn.init.zeros_(self.read.bias)

    def forward(self, fields, history):
        n = len(history)
        real, imag = self.initial(history).chunk(2, 1)
        start = torch.complex(real, imag)
        logit, angle, real, imag = self.update(fields).unflatten(0, (n, 20)).chunk(4, 2)
        retention = torch.sigmoid(logit + 1.0)
        transition = torch.polar(retention, torch.pi * torch.tanh(angle))
        drive = torch.complex(real, imag)
        if self.ordered:
            state = scan(transition, drive, start)
        else:
            state = drive + transition * start[:, None]
        message = torch.cat((state.real, state.imag), 2).flatten(0, 1)
        return fields + self.read(message)
