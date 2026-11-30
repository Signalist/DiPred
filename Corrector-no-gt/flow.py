"""Release one forecast using only the initial history and previous predicted states."""
import csv
import hashlib
import json
import os
from pathlib import Path

import h5py
import numpy as np
import torch

from reliability.backbone import configure
from reliability.networks import DynamicsDiffusion20

ROOT = Path(__file__).resolve().parent
_bundled_source = ROOT.parent if (ROOT.parent / 'reliability' / 'networks.py').is_file() else ROOT.parent / 'Corrector'
SOURCE = Path(os.environ.get('DIPRED_SOURCE_ROOT', _bundled_source)).expanduser()
RESULTS = ROOT / 'results'
RAW = Path(os.environ.get('DIPRED_DATA_ROOT', ROOT.parents[1] / 'OLD/REALPDE/realpdebench-competition/data/train_real')).expanduser()
PROTOCOL = SOURCE / 'results/residual_dynamics/protocol.json'
CHECKPOINT = SOURCE / 'reliability/checkpoints/current.pt'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(path, rows):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def records(split):
    if split not in ('train', 'development'):
        raise ValueError('Exploration is restricted to train and development.')
    return json.loads(PROTOCOL.read_text())['records'][split]


def cases(split, starts, horizon):
    return [dict(r, start=s) for s in starts for r in records(split)
            if s + 20 + horizon <= r['frames']]


def fields(rows, offset, count):
    data = []
    for row in rows:
        s = row['start'] + offset
        with h5py.File(RAW / row['file'], 'r') as f:
            arr = np.stack([f[c][s:s + count][:, ::2, ::2] for c in ('u', 'v')])
        assert arr.shape == (2, count, 32, 64) and np.isfinite(arr).all()
        data.append(arr)
    return torch.from_numpy(np.stack(data)).float().cuda()


class Native:
    def __init__(self):
        configure()
        assert sha(CHECKPOINT) == json.loads(PROTOCOL.read_text())['frozen']['packaged_checkpoint_sha256']
        ck = torch.load(CHECKPOINT, map_location='cuda')
        self.net = DynamicsDiffusion20(ck['dynamics_scale']).cuda().eval().requires_grad_(False)
        self.net.load_state_dict(ck['predictor'])
        self.mean, self.std = [ck['normalization'][k].cuda() for k in ('mean', 'std')]

    @torch.no_grad()
    def __call__(self, history):
        return self.net.rollout((history - self.mean) / self.std, sign=0) * self.std + self.mean


def blocks(native, initial, horizon, stride, correct):
    if stride not in (5, 10, 20) or horizon % stride:
        raise ValueError((horizon, stride))
    history = initial
    for t in range(0, horizon, stride):
        base = native(history)[:, :, :stride]
        adjustment = correct(initial, history, base, t)
        pred = base + adjustment
        yield t, history, base, pred
        history = torch.cat([history, pred], dim=2)[:, :, -20:].contiguous()


def zero(initial, history, base, t):
    return torch.zeros_like(base)
