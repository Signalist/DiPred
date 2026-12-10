"""Lead-wise correction with physically anchored shallow and deep coordinates."""
import torch
from torch import nn
from torch.nn import functional as F

from research.residual_20to20.models import Codec, PATCH, WIDTH, pack, unpack


class PositionCorrector(nn.Module):
    """Shared heads and decoders for every arm, including zero constraint."""

    def __init__(self, codec_state, mean, scale, rms):
        super().__init__()
        self.codec = Codec('reconstruction')
        self.codec.load_state_dict(codec_state)
        self.codec.requires_grad_(False)
        self.register_buffer('mean', mean.reshape(1, 2, 1, 1, 1))
        self.register_buffer('scale', scale.reshape(1, 2, 1, 1, 1))
        self.register_buffer('rms', torch.as_tensor(rms).reshape(()))
        self.register_buffer('lead', torch.linspace(0., 1., 20).view(1, 20, 1, 1, 1))
        self.context = nn.Sequential(
            nn.Conv2d(80, 32, 1), nn.SiLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.SiLU(),
        )
        self.shallow = nn.Conv2d(2*WIDTH + 33, WIDTH, 1)
        self.deep = nn.Sequential(nn.Conv2d(WIDTH, WIDTH, 3, padding=1), nn.SiLU(),
                                  nn.Conv2d(WIDTH, WIDTH, 1))
        for layer in (self.shallow, self.deep[-1]):
            nn.init.normal_(layer.weight, std=.012)
            nn.init.zeros_(layer.bias)

    def forward(self, history, base, features=False):
        n, _, t, h, w = base.shape
        hist = (history - self.mean) / self.scale
        pred = (base - self.mean) / self.scale
        coarse = F.avg_pool2d(torch.cat((hist, pred), dim=1).reshape(n, 4*t, h, w), PATCH)
        context = self.context(coarse)
        ny, nx = context.shape[-2:]
        native = pack(pred.transpose(1, 2).flatten(0, 1)).view(n, t, WIDTH, ny, nx)
        latest = pack(hist[:, :, -1]).unsqueeze(1).expand(-1, t, -1, -1, -1)
        context = context.unsqueeze(1).expand(-1, t, -1, -1, -1)
        lead = self.lead.expand(n, t, 1, ny, nx)
        inputs = torch.cat((context, native, latest, lead), dim=2).flatten(0, 1)
        z1 = self.shallow(inputs)
        z2 = z1 + self.deep(z1)
        # Both student taps use the same frozen coordinate-to-physical readout.
        z0 = torch.zeros_like(z1[:1])
        d0 = self.codec.decode(z0)
        decoded = .5 * (self.codec.decode(z1) + self.codec.decode(z2)) - d0
        correction = unpack(decoded).reshape(n, t, 2, h, w).transpose(1, 2) * self.rms
        if features:
            return correction, z1.unflatten(0, (n, t)), z2.unflatten(0, (n, t))
        return correction

    @torch.no_grad()
    def teacher(self, residual):
        n, _, t, _, _ = residual.shape
        src = pack((residual / self.rms).transpose(1, 2).flatten(0, 1))
        return (self.codec.encode(src) - self.codec.encode(torch.zeros_like(src[:1]))).unflatten(0, (n, t))


def load_position(path, device):
    checkpoint = torch.load(path, map_location=device)
    weights = checkpoint['model']
    codec = {key[6:]: val
             for key, val in weights.items() if key.startswith('codec.')}
    model = PositionCorrector(codec, weights['mean'], weights['scale'], weights['rms']).to(device)
    model.load_state_dict(weights)
    return model.eval()
