import hashlib
import json
import subprocess
from pathlib import Path

import torch
from torch import nn

from reliability.backbone import configure
from reliability.networks import DynamicsDiffusion20

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CONFIG = json.loads((HERE / 'protocol.json').read_text())
SOURCE_PROTOCOL = ROOT / 'results/residual_dynamics/protocol.json'
CHECKPOINT = ROOT / 'reliability/checkpoints/current.pt'
WINDOW = 20

# model family, regularizer, randomized edges
ARMS = {
    'C0': ('C', None, False),
    'CT': ('C', 'time', False),
    'CS': ('C', 'sub', False),
    'CM': ('C', 'mode', False),
    'CS_shuffle': ('C', 'sub', True),
    'CM_shuffle': ('C', 'mode', True),
    'R0': ('R', None, False),
    'RS': ('R', 'sub', False),
    'RM': ('R', 'mode', False),
    'RS_shuffle': ('R', 'sub', True),
    'RM_shuffle': ('R', 'mode', True),
    'R0_no_prev': ('N', None, False),
    'RS_no_prev': ('N', 'sub', False),
    'RM_no_prev': ('N', 'mode', False),
}


def sha(path):
    with path.open('rb') as handle:
        return hashlib.sha256(handle.read()).hexdigest()


class Native(nn.Module):
    """Unmodified DiPred implementation and packaged normalization."""

    def __init__(self, device='cuda'):
        super().__init__()
        configure()
        expected = json.loads(SOURCE_PROTOCOL.read_text())['frozen']['packaged_checkpoint_sha256']
        if sha(CHECKPOINT) != expected:
            raise RuntimeError('Frozen DiPred checkpoint digest mismatch')
        ck = torch.load(CHECKPOINT, map_location=device)
        self.predictor = DynamicsDiffusion20(ck['dynamics_scale']).to(device)
        self.predictor.load_state_dict(ck['predictor'])
        self.register_buffer('mean', ck['normalization']['mean'])
        self.register_buffer('std', ck['normalization']['std'])
        self.eval().requires_grad_(False)
        self.calls = 0

    @torch.no_grad()
    def forward(self, history):
        self.calls += 1
        normal = (history - self.mean) / self.std
        return self.predictor.rollout(normal, seed=500000, sign=0) * self.std + self.mean

    def provenance(self):
        return {
            'initial_corr_commit': CONFIG['corr_commit'],
            'run_git_head': subprocess.check_output(
                ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
            'checkpoint': str(CHECKPOINT.relative_to(ROOT)),
            'checkpoint_sha256': sha(CHECKPOINT),
            'source_protocol_sha256': sha(SOURCE_PROTOCOL),
            'native_code_sha256': {
                p: sha(ROOT / p) for p in ('reliability/backbone.py', 'reliability/networks.py')
            },
            'channel_mean': self.mean.flatten().tolist(),
            'channel_std': self.std.flatten().tolist(),
            'dynamics_scale': self.predictor.net.scale.flatten().tolist(),
            'betas': self.predictor.betas.tolist(),
            'initial_noise_multiplier': 0,
            'sampler_seed': 500000,
            'paths_per_window': 1,
            'sampler_calls_per_window': 1,
            'denoiser_calls_per_window': 4,
            'torch': str(torch.__version__),
            'cuda': torch.version.cuda,
            'gpu': torch.cuda.get_device_name(self.mean.device) if self.mean.is_cuda else None,
        }


class Context(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.Conv2d(120, 32, 1), nn.SiLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.SiLU(),
            nn.Conv2d(32, 32, 3, padding=3, dilation=3), nn.SiLU(),
        )


class Corrector(nn.Module):
    def __init__(self, family):
        super().__init__()
        self.family = family
        self.context = Context()
        if family == 'C':
            self.head = nn.Sequential(
                nn.Conv2d(32, 24, 3, padding=2, dilation=2), nn.SiLU(),
                nn.Conv2d(24, 40, 1),
            )
            output_layers = [self.head[-1]]
        else:
            self.init = nn.Sequential(
                nn.Conv2d(35, 12, 3, padding=1), nn.SiLU(), nn.Conv2d(12, 2, 1),
            )
            self.step_context = nn.Conv2d(32, 12, 3, padding=1)
            self.step_base = nn.Linear(5, 12, bias=False)
            self.step_state = nn.Conv2d(2, 12, 1, bias=False)
            self.step_output = nn.Conv2d(12, 2, 1)
            output_layers = [self.init[-1], self.step_output]
        for layer in output_layers:
            nn.init.normal_(layer.weight, std=0.02)
            nn.init.zeros_(layer.bias)

    def forward(self, initial, history, base):
        batch, _, _, ny, nx = base.shape
        context = self.context(torch.cat([
            array.reshape(batch, -1, ny, nx) for array in (initial, history, base)
        ], dim=1))
        if self.family == 'C':
            return self.head(context).reshape_as(base)
        lead = torch.ones_like(base[:, :1, 0])
        frames = [self.init(torch.cat([context, base[:, :, 0], lead * 0], dim=1))]
        time = torch.arange(1, WINDOW, device=base.device, dtype=base.dtype) / (WINDOW - 1)
        time = time.view(1, 1, -1, 1, 1).expand(batch, 1, -1, ny, nx)
        local = torch.cat((base[:, :, :-1], base[:, :, 1:], time), dim=1)
        forcing = self.step_base(local.permute(0, 2, 3, 4, 1)).permute(0, 1, 4, 2, 3)
        forcing = forcing + self.step_context(context).unsqueeze(1)
        for t, condition in enumerate(forcing.unbind(1), start=1):
            state = frames[-1] if self.family == 'R' else base[:, :, t] - base[:, :, t - 1]
            frames.append(self.step_output(torch.nn.functional.silu(condition + self.step_state(state))))
        return torch.stack(frames, dim=2)


def correction(model, initial, history, base, mean, scale):
    if model is None:
        return torch.zeros_like(base)
    return model(*[(x - mean) / scale for x in (initial, history, base)]) * scale


def rollout(native, model, initial, windows, mean, scale):
    """The only deployment-level input is the initial observed window."""
    history = initial
    for _ in range(windows):
        base = native(history)
        delta = correction(model, initial, history, base, mean, scale)
        published = base + delta
        yield history, base, delta, published
        history = published


def residual_target(future, base, scale):
    return (future - base) / scale
