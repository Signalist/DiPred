"""Read and transport locally cross-validated evidence from the observed window."""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from episode_model import UNIT

ARMS = ("response_signed", "response_absolute", "response_rotated",
        "response_parallel", "response_history_query")


def patch_mean(value):
    n, *inside, h, w = value.shape
    return F.avg_pool2d(value.reshape(n, -1, h, w), 3, stride=1, padding=1,
                        count_include_pad=False).reshape(n, *inside, h, w)


@torch.no_grad()
def local_response(error):
    """Predict each late error using a map fit at the other two cutoffs."""
    assert error.shape[1:3] == (2, 6)
    x, y = error.double().unflatten(2, (3, 2)).unbind(3)
    observations = torch.stack((x, y), dim=-1)
    xx = patch_mean(x.unsqueeze(1) * x.unsqueeze(2))
    xy = patch_mean(x.unsqueeze(2) * y.unsqueeze(1))
    # The two rolls exclude the cutoff whose late direction we will verify.
    support = [(v.roll(1, 3) + v.roll(-1, 3)).permute(0, 3, 4, 5, 1, 2)
               for v in (xx, xy)]
    gram, rhs = support
    eig = torch.linalg.eigvalsh(gram).clamp_min(0).permute(0, 4, 1, 2, 3)
    trace = eig.sum(1, keepdim=True)
    damping = .01 + .06 * trace[:, 0]
    operator = torch.linalg.solve(gram + damping[..., None, None] *
                                  torch.eye(2, dtype=gram.dtype, device=gram.device), rhs)
    p = torch.einsum("nshwio,nishw->noshw", operator, x)
    xnorm, ynorm = (z.norm(dim=1, keepdim=True) for z in (x, y))
    pnorm = p.norm(dim=1, keepdim=True)
    base = torch.cat((xnorm.asinh(), ynorm.asinh(), pnorm.asinh(),
                      trace.sqrt().asinh(), 2 * eig[:, :1] / trace.clamp_min(1e-9)), dim=1)
    return observations.to(error), p.to(error), base.to(error)


def evidence(error, pred, base, mode):
    truth = error[..., 1]
    if mode == "response_rotated":
        pred = torch.stack((-pred[:, 1], pred[:, 0]), dim=1)
    cross = (pred * truth).sum(1, keepdim=True)
    if mode == "response_absolute":
        cross = cross.abs()
    p2, e2 = (v.square().sum(1, keepdim=True) for v in (pred, truth))
    cosine = cross / (p2 * e2).clamp_min(1e-10).sqrt()
    utility = (2 * cross - p2) / (p2 + e2 + .04)
    return torch.cat((base, cosine.clamp(-1, 1), utility), dim=1)


@dataclass
class ResponseInputs:
    current: torch.Tensor
    explicit: torch.Tensor
    support: torch.Tensor
    error: torch.Tensor
    predicted: torch.Tensor
    base: torch.Tensor
    anchor: torch.Tensor

    def __len__(self):
        return len(self.anchor)

    @classmethod
    def from_episode(cls, episode):
        observed, predicted, base = local_response(episode.outcomes)
        return cls(episode.current, episode.physics[:, -4:], episode.history_features,
                   observed, predicted, base, episode.anchor)

    def view(self, ids, mode):
        explicit = self.explicit[ids]
        if mode == "response_history_query":
            explicit = explicit[:, 2:].repeat(1, 2, 1, 1, 1)
        d = self.error[ids]
        e = evidence(d, self.predicted[ids], self.base[ids], mode)
        return torch.cat((self.current[ids], explicit), dim=1), self.support[ids], d, e

    @classmethod
    def merge(cls, *packets):
        return cls(*(torch.cat([getattr(value, key) for value in packets])
                     for key in cls.__dataclass_fields__))


def independent_mix(proposal, gate):
    """Sum all earlier proposals with weights determined by the current step."""
    step = torch.arange(proposal.shape[2], device=proposal.device)
    distance = step[:, None] - step[None, :]
    coefficient = gate.unsqueeze(3).pow(distance.clamp_min(0)[None, None, :, :, None, None])
    weight = (1 - gate.unsqueeze(3)) * coefficient * (distance >= 0)[None, None, :, :, None, None]
    return (proposal.unsqueeze(2) * weight).sum(dim=3)


def propagate(proposal, gate, mode, reset=False):
    if mode == "response_parallel":
        return independent_mix(proposal, gate)
    state = torch.zeros_like(proposal[:, :, 0])
    sequence = []
    for present, retain in zip(proposal.unbind(2), gate.unbind(2)):
        state = (1 - retain) * present + retain * state
        sequence.append(state)
        if reset:
            state = torch.zeros_like(state)
    return torch.stack(sequence, dim=2)


class ResponseReliability(nn.Module):
    def __init__(self):
        super().__init__()
        self.visible = nn.Sequential(nn.Conv3d(16, 18, 3, padding=1), nn.SiLU(),
                                     nn.Conv3d(18, 16, (3, 1, 1), padding=(3, 0, 0),
                                               dilation=(3, 1, 1)), nn.SiLU())
        self.content = nn.Sequential(nn.Conv3d(28, 16, (1, 3, 3), padding=(0, 1, 1)), nn.SiLU(),
                                     nn.Conv3d(16, 12, 1))
        self.quality = nn.Sequential(nn.Conv3d(7, 10, 1), nn.SiLU(), nn.Conv3d(10, 4, 1))
        self.query = nn.Conv3d(16, 4, 1)
        self.state = nn.Sequential(nn.Conv3d(24, 16, (1, 3, 3), padding=(0, 1, 1)), nn.SiLU())
        self.proposal = nn.Conv3d(16, 8, 1)
        self.gate = nn.Conv3d(16, 8, 1)
        self.decode = nn.Sequential(nn.Conv3d(32, 18, (1, 3, 3), padding=(0, 1, 1)), nn.SiLU(),
                                    nn.Conv3d(18, 2, 1))
        nn.init.zeros_(self.decode[-1].weight)
        nn.init.zeros_(self.decode[-1].bias)

    def forward(self, current, support, error, grades, mode, reset=False):
        instant = self.visible(current)
        features = torch.cat((support.unflatten(2, (3, 2)).transpose(2, 3).flatten(1, 2),
                              error.asinh().movedim(-1, 2).flatten(1, 2)), dim=1)
        key, value = self.content(features).split((4, 8), dim=1)
        confidence = key + self.quality(grades)
        logits = torch.einsum("ncthw,ncshw->ntshw", self.query(instant), confidence) * .5
        weights = logits.softmax(dim=2)
        retrieved = torch.einsum("ntshw,ncshw->ncthw", weights, value)
        local = self.state(torch.cat((instant, retrieved), dim=1))
        proposal = self.proposal(local).tanh()
        gate = self.gate(local).sigmoid()
        state = propagate(proposal, gate, mode, reset)
        residual = self.decode(torch.cat((instant, retrieved, state), dim=1))
        delta = UNIT * F.interpolate(residual, size=(20, 32, 64), mode="trilinear", align_corners=False)
        return delta, state, weights, gate
