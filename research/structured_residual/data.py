import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from .core import CONFIG, SOURCE_PROTOCOL, WINDOW, correction, residual_target


def load_cases(data_root, split, device, smoke=False):
    if split not in ('train', 'development'):
        raise ValueError('Only the documented train/development records are used')
    source = json.loads(SOURCE_PROTOCOL.read_text())
    records = source['records'][split]
    starts = CONFIG[f'{split}_starts']
    maximum = CONFIG['horizon'] if split == 'development' else max(s[0] for s in CONFIG['stages']) * WINDOW
    if smoke:
        records = records[:4]
        starts = starts[:1]
        maximum = min(maximum, 40)
    cases = []
    receipts = []
    for record in records:
        path = Path(data_root) / record['file']
        with h5py.File(path, 'r') as handle:
            if handle['u'].shape != (record['frames'], 64, 128) or handle['v'].shape != handle['u'].shape:
                raise ValueError(f'Unexpected physical grid or record length in {path}')
            span = slice(min(starts), min(record['frames'], max(starts) + maximum + WINDOW))
            data = np.stack([handle[key][span, ::2, ::2] for key in ('u', 'v')])
        if not np.isfinite(data).all():
            raise ValueError(f'Non-finite velocity data in {path}')
        frame_data = torch.as_tensor(data, device=device, dtype=torch.float32)
        receipts.append({
            **record, 'offset': span.start, 'stop_exclusive': span.stop,
            'downsampled_input_sha256': hashlib.sha256(data.tobytes()).hexdigest(),
        })
        for start in starts:
            length = min(maximum, ((record['frames'] - start - WINDOW) // WINDOW) * WINDOW)
            if length < WINDOW:
                continue
            if split == 'development' and length != maximum:
                raise ValueError('The long-horizon development cohort must be identical at all horizons')
            offset = start - span.start
            cases.append(({**record, 'start': start}, frame_data[:, offset:offset + WINDOW + length]))
    return cases, receipts


def normalization(cases):
    # Count physical frames once even when labeled training segments overlap.
    total = square = None
    samples = 0
    ends = {}
    for record, field in cases:
        start = record['start']
        first = max(0, ends.get(record['file'], start) - start)
        actual = field[:, first:].double()
        if actual.numel() == 0:
            continue
        dims = (1, 2, 3)
        part = actual.sum(dims)
        part_square = actual.square().sum(dims)
        total = part if total is None else total + part
        square = part_square if square is None else square + part_square
        samples += actual[0].numel()
        ends[record['file']] = start + field.size(1)
    mean = total / samples
    std = (square / samples - mean.square()).sqrt()
    return mean.float().view(1, 2, 1, 1, 1), std.float().view(1, 2, 1, 1, 1)


@torch.no_grad()
def policy_cache(native, model, cases, depth, mean, scale):
    """Regenerate labels using the frozen-backbone output on this policy's history."""
    batch_size = CONFIG['rollout_batch']
    max_depth = [field.size(1) // WINDOW - 1 for _, field in cases]
    initial = torch.stack([x[:, :WINDOW] for _, x in cases])
    histories, bases, targets, case_ids = [], [], [], []
    for start in range(0, len(cases), batch_size):
        ids = torch.arange(start, min(start + batch_size, len(cases)), device=initial.device)
        index = ids.tolist()
        origin = history = initial[ids]
        for w in range(min(depth, max(max_depth[i] for i in index))):
            remaining = [j for j, i in enumerate(index) if max_depth[i] > w]
            if len(remaining) != len(index):
                ids = ids[remaining]
                index = [index[j] for j in remaining]
                origin, history = origin[remaining], history[remaining]
            base = native(history)
            target = torch.stack([cases[i][1][:, (w + 1) * WINDOW:(w + 2) * WINDOW] for i in index])
            histories.append(history)
            bases.append(base)
            targets.append(residual_target(target, base, scale))
            case_ids.append(ids)
            if w + 1 < depth:
                history = base + correction(model, origin, history, base, mean, scale)
    return initial, *(torch.cat(x) for x in (histories, bases, targets, case_ids))
