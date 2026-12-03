"""Forecast correctors whose only inputs are legal release-time fields."""

import json

import torch
from torch import nn

from ..structured_residual.core import Context, Corrector, WINDOW
from ..structured_residual.spectrum import describe, regularizer as raw_regularizer, similarities
from .data import CFG, HERE
from .models import Codec, WIDTH, pack, project, unpack, decode_many

TRAINING = json.loads((HERE / 'corrector.json').read_text())

# architecture, frozen codec, loss coordinates, loss, shuffled loss, spectral input
ARMS = {
    'C0': ('C', None, None, None, False, 'none'),
    'CS': ('C', None, 'raw', 'sub', False, 'none'),
    'CM': ('C', None, 'raw', 'mode', False, 'none'),
    'R0': ('R', None, None, None, False, 'none'),
    'RS': ('R', None, 'raw', 'sub', False, 'none'),
    'RM': ('R', None, 'raw', 'mode', False, 'none'),
    'CLS': ('C', 'learned', 'latent', 'sub', False, 'none'),
    'CLM': ('C', 'learned', 'latent', 'mode', False, 'none'),
    'CLS_shuffle': ('C', 'learned', 'latent', 'sub', True, 'none'),
    'CLS_random': ('C', 'random', 'latent', 'sub', False, 'none'),
    'Z0': ('Z', 'learned', None, None, False, 'none'),
    'ZSVD': ('Z', 'learned', None, None, False, 'ordered'),
    'ZSVD_shuffle': ('Z', 'learned', None, None, False, 'shuffled'),
    'P0': ('Z', 'raw', None, None, False, 'none'),
    'PSVD': ('Z', 'raw', None, None, False, 'ordered'),
}


class LatentCorrector(nn.Module):
    """Recurrent correction conditioned on spectral features of a proposed latent path."""

    def __init__(self, codec, scale, residual_rms, spectral='none'):
        super().__init__()
        self.codec = codec.requires_grad_(False)
        self.register_buffer('velocity_scale', scale.reshape(1, 2, 1, 1, 1))
        self.register_buffer('residual_rms', torch.as_tensor(residual_rms))
        self.spectral = spectral
        self.context = nn.Sequential(Context(), nn.AvgPool2d(CFG['patch']))
        self.proposal = nn.Sequential(
            nn.Conv2d(3 * WIDTH + 1, WIDTH, 1), nn.SiLU(),
            nn.Conv2d(WIDTH, WIDTH, 3, padding=1),
        )
        self.bottleneck = nn.Sequential(nn.Conv2d(WIDTH, CFG['rank'], 1),
                                        nn.Conv2d(CFG['rank'], WIDTH, 1))
        self.transition = nn.Sequential(nn.Conv2d(3 * WIDTH, WIDTH, 1), nn.SiLU(),
                                        nn.Conv2d(WIDTH, WIDTH, 1))
        for tail in (self.proposal[-1], self.transition[-1]):
            nn.init.normal_(tail.weight, std=0.012)
            nn.init.zeros_(tail.bias)

    def forward(self, initial, history, base):
        batch, _, _, ny, nx = base.shape
        context = self.context(torch.cat([field.reshape(batch, -1, ny, nx)
                                          for field in (initial, history, base)], dim=1))
        native = pack(base.transpose(1, 2).flatten(0, 1)).unflatten(0, (batch, WINDOW))
        local_size = native.shape[-2:]
        prev = torch.cat((native[:, :1], native[:, :-1]), dim=1)
        pos = torch.linspace(0, 1, WINDOW, dtype=base.dtype, device=base.device)
        pos = pos.reshape(1, WINDOW, 1, 1, 1).expand(batch, WINDOW, 1, *local_size)
        context = context[:, None].expand(-1, WINDOW, -1, -1, -1)
        proposal = self.proposal(torch.cat((context, prev, native, pos), dim=2).flatten(0, 1))
        proposal = proposal.unflatten(0, (batch, WINDOW))
        carry = proposal
        if self.spectral != 'none':
            carry = project(proposal, differentiate=self.training)
        if self.spectral == 'shuffled':
            # Rotate within the window so the spectral channel retains equal usage.
            carry = carry.roll(TRAINING['spectral_shift'], dims=1)
        descriptor = self.bottleneck(carry.flatten(0, 1)).unflatten(0, (batch, WINDOW))
        states = [proposal[:, 0]]
        for step in range(1, WINDOW):
            features = torch.cat((states[-1], proposal[:, step], descriptor[:, step - 1]), dim=1)
            states.append(proposal[:, step] + self.transition(features))
        z = torch.stack(states, dim=1)
        physical = unpack(decode_many(self.codec, z).flatten(0, 1)).unflatten(0, (batch, WINDOW))
        return physical.transpose(1, 2) * (self.residual_rms / self.velocity_scale)


def latent_penalty(delta, codec, rms, mode, order):
    field = pack((delta / rms).transpose(1, 2).flatten(0, 1))
    # The learned coordinate origin should represent zero physical correction.
    z = codec.encode(field) - codec.encode(torch.zeros_like(field[:1]))
    z = z.unflatten(0, (delta.size(0), WINDOW)).index_select(1, order)
    q, stats = describe(z, patch=1, stride=1, k=CFG['rank'], differentiate=True, individual=mode)
    good = stats['mode_ok' if mode else 'sub_ok']
    valid = good[:, 1:] & good[:, :-1]
    similarity = similarities(q[:, :-1], q[:, 1:], mode)
    penalty = ((1 - similarity) * valid).sum() / valid.sum().clamp_min(1)
    return penalty, valid.float().mean()


def penalty(delta, coordinates, kind, codec, rms, order):
    if coordinates == 'raw':
        return raw_regularizer(delta, kind, order)
    return latent_penalty(delta, codec, rms, kind == 'mode', order)


def parameterized(family, codec_variant, scale, rms, spectral):
    if family != 'Z':
        return Corrector(family)
    return LatentCorrector(Codec(codec_variant), scale, rms, spectral)
