"""Fit matched CNN and kinematic heads using the fixed registered trajectories."""
import argparse
import copy
import json
import time
from pathlib import Path

import torch
from torch import nn

from research.residual_20to20.data import CFG, digest
from research.structured_residual.core import Corrector, configure
from .physics import basis

# Only one design setting changes relative to the named parent, unless noted.
ARMS = {
    'standard': {},
    'physical': {'physical': True},
    'dedup': {'physical': True, 'dedup': True},
    'expanded': {'physical': True, 'dedup': True, 'expanded': True},
    'narrow': {'physical': True, 'dedup': True, 'expanded': True, 'width': 20},
    'zero': {'physical': True, 'dedup': True, 'expanded': True, 'zero': True},
    'bounded': {'physical': True, 'dedup': True, 'expanded': True, 'zero': True, 'bounded': True},
    'matched': {'physical': True, 'dedup': True, 'expanded': True, 'zero': True, 'width': 32,
                'head_width': 22},
    'transport': {'physical': True, 'dedup': True, 'expanded': True, 'zero': True, 'width': 32,
                  'head_width': 20, 'kind': 'transport'},
    'phase': {'physical': True, 'dedup': True, 'expanded': True, 'zero': True, 'width': 32,
              'head_width': 20, 'kind': 'phase'},
    'amplitude': {'physical': True, 'dedup': True, 'expanded': True, 'zero': True, 'width': 32,
                  'head_width': 20, 'kind': 'amplitude'},
}
SEEDS = tuple(CFG['seeds'])
EVALUATION_STEPS = (0, 100, 200, 300, 450, 600)
BASELINE_ARMS = tuple(ARMS)[:7]


class Head(nn.Module):
    def __init__(self, config, mean, scale, spacing):
        super().__init__()
        self.config = config
        self.spacing = spacing
        self.register_buffer('mean', mean.clone())
        self.register_buffer('scale', scale.clone())
        self.kind = config.get('kind', 'direct')
        self.indices = {'direct': (), 'transport': (0, 1, 2, 3), 'phase': (0, 1, 2),
                        'amplitude': (3,)}[self.kind]
        self.net = Corrector('C')
        width = config.get('width', 32)
        head_width = config.get('head_width', 24)
        inputs = 80 if config.get('dedup') else 120
        outputs = 20 * len(self.indices) if self.indices else 40
        self.net.context[0] = nn.Conv2d(inputs, width, 1)
        self.net.context[2] = nn.Conv2d(width, width, 3, padding=1)
        self.net.context[4] = nn.Conv2d(width, width, 3, padding=3, dilation=3)
        self.net.head[0] = nn.Conv2d(width, head_width, 3, padding=2, dilation=2)
        self.net.head[-1] = nn.Conv2d(head_width, outputs, 1)
        nn.init.zeros_(self.net.head[-1].bias)
        if config.get('zero'):
            nn.init.zeros_(self.net.head[-1].weight)
        else:
            nn.init.normal_(self.net.head[-1].weight, std=.02)

    def coefficients(self, history, base):
        inputs = [(x - self.mean).flatten(1, 2) for x in (history, base)]
        divisor = self.scale.flatten().repeat_interleave(20)[None, :, None, None]
        normalized = [x / divisor for x in inputs]
        if not self.config.get('dedup'):
            normalized.insert(0, normalized[0])
        return self.net.head(self.net.context(torch.cat(normalized, dim=1)))

    def forward(self, history, base):
        raw = self.coefficients(history, base)
        if self.indices:
            b = basis(history, base, self.spacing)[:, self.indices]
            coefficients = 2 * (raw.reshape(raw.size(0), len(self.indices), 20, *raw.shape[-2:])/2).tanh()
            return (coefficients.unsqueeze(2) * b).sum(1)
        out = raw.reshape_as(base)
        if self.config.get('bounded'):
            out = .1 * (out/.1).tanh()
        return out * self.scale


def corpus(root, role, device):
    manifest = json.loads((root / 'corpus.json').read_text())
    parts = []
    for file, checksum in manifest['roles'][role].items():
        path = root / role / (Path(file).stem + '.pt')
        if digest(path) != checksum:
            raise ValueError(f'Changed corpus member: {path}')
        parts.append(torch.load(path, map_location='cpu'))
    spacing = parts[0]['grid']
    if not all(torch.allclose(torch.tensor(spacing), torch.tensor(row['grid']), rtol=1e-4)
               for row in parts):
        raise ValueError('A shared signed grid is required by the direct CNN')
    sizes = [len(row['starts']) for row in parts]
    ids = torch.arange(len(parts), device=device).repeat_interleave(torch.tensor(sizes, device=device))
    original = torch.tensor([s in CFG[f'{role}_starts'] for row in parts for s in row['starts']],
                            device=device)
    tensors = tuple(torch.cat([row[key] for row in parts]).to(device) for key in ('history', 'base', 'truth'))
    return tensors, ids, original, spacing


@torch.no_grad()
def performance(head, tensors, tracks):
    h, b, x = tensors
    values = []
    for hi, bi, xi in zip(h.split(16), b.split(16), x.split(16)):
        r, c = xi - bi, head(hi, bi)
        values.append(torch.stack(((r-c).square(), r.square(), 2*r*c, c.square())).mean((2, 3, 4, 5)))
    values = torch.cat(values, dim=1)
    mean = torch.stack([values[:, tracks == track].mean(1) for track in tracks.unique()]).mean(0)
    mse, r2, two_a, q = map(float, mean)
    return {'mse': mse, 'native_mse': r2, '2A': two_a, 'Q': q,
            'rho': two_a / max(2*(r2*q)**.5, 1e-30)}


def reopen(path, device):
    ck = torch.load(path, map_location=device)
    model = Head(ck['config'], ck['mean'], ck['scale'], ck['spacing']).to(device)
    model.load_state_dict(ck['state'])
    return model.eval()


def fit(root, output, names):
    configure()
    output.mkdir(parents=True, exist_ok=True)
    device = 'cuda'
    training, train_tracks, original, spacing = corpus(root, 'fit', device)
    selection, selection_tracks, _, _ = corpus(root, 'selection', device)
    combined = torch.cat((training[0][original], training[2][original]), 2)
    mean = combined.mean((0, 2, 3, 4), keepdim=True)
    scale = combined.std((0, 2, 3, 4), keepdim=True)
    del combined
    source = digest(Path(__file__))
    corpus_sha = digest(root / 'corpus.json')
    for name in names:
        config = ARMS[name]
        chosen = torch.where(torch.ones_like(original) if config.get('expanded') else original)[0]
        fixed_train = chosen[::max(1, len(chosen)//120)]
        for seed in SEEDS:
            stem = output / f'{name}-{seed}'
            receipt = stem.with_suffix('.json')
            if receipt.exists():
                saved = json.loads(receipt.read_text())
                if (saved['source_sha256'], saved['corpus_sha256'], saved['checkpoint_sha256']) != (
                        source, corpus_sha, digest(stem.with_suffix('.pt'))):
                    raise ValueError(f'Incompatible saved experiment: {stem}')
                continue
            torch.manual_seed(seed)
            generator = torch.Generator().manual_seed(seed + 2700)
            head = Head(config, mean, scale, spacing).to(device)
            opt = torch.optim.AdamW(head.parameters(), lr=.0007, weight_decay=.0001)
            normalizer = scale.square().mean().sqrt() if config.get('physical') else scale
            trace = []
            best = float('inf')
            start = time.monotonic()
            for step in range(EVALUATION_STEPS[-1] + 1):
                if step:
                    ids = chosen[torch.randint(len(chosen), (8,), generator=generator).to(device)]
                    h, b, x = (field[ids] for field in training)
                    opt.zero_grad(set_to_none=True)
                    loss = ((head(h, b) - (x-b)) / normalizer).square().mean()
                    loss.backward()
                    nn.utils.clip_grad_norm_(head.parameters(), 1, error_if_nonfinite=True)
                    opt.step()
                if step in EVALUATION_STEPS:
                    valid = performance(head, selection, selection_tracks)
                    train = performance(head, tuple(x[fixed_train] for x in training), train_tracks[fixed_train])
                    trace.append({'step': step, 'selection': valid, 'fit_sample': train})
                    if valid['mse'] < best:
                        best = valid['mse']
                        best_step = step
                        state = copy.deepcopy(head.state_dict())
            checkpoint = stem.with_suffix('.pt')
            torch.save({'state': state, 'config': config, 'mean': mean, 'scale': scale,
                        'spacing': spacing, 'seed': seed, 'arm': name, 'step': best_step}, checkpoint)
            receipt.write_text(json.dumps({'arm': name, 'seed': seed, 'config': config,
                                          'best_step': best_step, 'trace': trace,
                                          'fit_origins': len(chosen), 'selection_origins': len(selection[0]),
                                          'seconds': time.monotonic() - start,
                                          'params': sum(p.numel() for p in head.parameters()),
                                          'source_sha256': source, 'corpus_sha256': corpus_sha,
                                          'checkpoint_sha256': digest(checkpoint)}, indent=2) + '\n')
            print(name, seed, best_step, best, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('corpus', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--arms', nargs='+', choices=tuple(ARMS), default=tuple(ARMS))
    args = parser.parse_args()
    fit(args.corpus, args.output, args.arms)


if __name__ == '__main__':
    main()
