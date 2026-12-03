"""Read exactly 20 observed and 20 target frames per registered origin."""

import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from ..structured_residual.core import SOURCE_PROTOCOL, WINDOW

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / 'protocol.json').read_text())


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(2**20), b''):
            result.update(chunk)
    return result.hexdigest()


def roles():
    source = json.loads(SOURCE_PROTOCOL.read_text())['records']
    a = CFG['selection_re_group']
    return {'fit': [row for row in source['train'] if row['group'] != a],
            'selection': [row for row in source['train'] if row['group'] == a],
            'assessment': source['development']}


def load(root, role, device):
    fields, cases = [], []
    for row in roles()[role]:
        with h5py.File(root / row['file'], 'r') as source:
            for start in CFG[f'{role}_starts']:
                x = np.stack([source[k][start:start + 2 * WINDOW, ::2, ::2] for k in ('u', 'v')])
                if x.shape != (2, 2 * WINDOW, 32, 64) or not np.isfinite(x).all():
                    raise ValueError(f'Incomplete physical data for {row["file"]}/{start}')
                cases.append({**row, 'start': start,
                              'observed_sha256': hashlib.sha256(x[:, :WINDOW].tobytes()).hexdigest(),
                              'target_sha256': hashlib.sha256(x[:, WINDOW:].tobytes()).hexdigest()})
                fields.append(torch.from_numpy(x).float())
    return torch.stack(fields).to(device), cases


@torch.no_grad()
def predict_native(native, initial):
    if initial.ndim != 5 or initial.shape[1:] != (2, WINDOW, 32, 64):
        raise ValueError('Expected exactly 20 observed frames')
    return torch.cat([native(chunk) for chunk in initial.split(12)])
