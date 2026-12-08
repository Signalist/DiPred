"""Immutable common-state experiments. The native field always uses the actual input history."""
import hashlib
import json
import os
from pathlib import Path
import torch
from research.ordered_feedback.base import Bases
from research.ordered_feedback.measure import dataset
from research.ordered_feedback.register import CACHE as OLD_CACHE, RESULT as OLD_RESULTS
from research.ordered_feedback.stream import Stream
from predict_prefix import Predictor  # pin module order before legacy CORR imports
from external_data import read_window

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'
CACHE = OLD_CACHE.parent / 'physical-state'
REFERENCES = {'A': 'affine_mask', 'B': 'stack'}
ROLES = ('selection', 'locked12', 'historical22', 'cylinder7')


def rows_for(role):
    path = OLD_RESULTS / 'cylinder-identities.json' if role == 'cylinder7' else OLD_RESULTS.parent / 'source-lock.json'
    obj = json.loads(path.read_text())
    return obj if role == 'cylinder7' else obj['cases'][role]


def read_cases(role):
    if role != 'cylinder7':
        return dataset(role)
    values = []
    rows = rows_for(role)
    for row in rows:
        origins = [row['start'] + i * 40 for i in range(5)]
        parts, times = read_window(row, origins)
        uv = torch.cat(list(parts), 1)
        assert hashlib.sha256(uv.numpy().tobytes()).hexdigest() == row['window_sha']
        values.append(uv)
    return torch.stack(values), rows


def tape_path(rows, protocol):
    key = hashlib.sha256((''.join(r['window_sha'] for r in rows) + protocol + 'parent3f72b6de').encode()).hexdigest()
    return CACHE / (key + '.pt')


def common_tape(base, role, protocol, uv, rows):
    """Return common reference/native fields for fitting, paired probes and offline analysis only."""
    CACHE.mkdir(exist_ok=True)
    path = tape_path(rows, protocol)
    if path.exists():
        return torch.load(path)
    ref_path = OLD_RESULTS / f'{role}-{protocol}-tape.json'
    recorded = None
    if ref_path.exists():
        meta = json.loads(ref_path.read_text())
        old = OLD_CACHE / 'reference-tapes' / (meta['identity'] + '.pt')
        if old.exists():
            recorded = torch.load(old)
            assert hashlib.sha256(recorded.numpy().tobytes()).hexdigest() == meta['field_sha']
    pairs = []
    for i in range(0, len(uv), 5):
        batch = uv[i:i+5]
        h = batch[:,:,:20].cuda().contiguous()
        stream = None if recorded is not None else Stream(base, REFERENCES[protocol], protocol, h)
        chunks = []
        for j in range(9):
            b = base.e.native(h.contiguous())
            p = recorded[i:i+len(h),j].cuda() if recorded is not None else stream.issue()
            chunks.append(torch.stack([b, p], 1).cpu())
            if protocol == 'B':
                h = batch[:,:,20*(j+1):20*(j+2)].cuda()
                if stream is not None:
                    stream.reveal(h)
            else:
                h = p
        pairs.append(torch.stack(chunks, 1))
    result = torch.cat(pairs)
    temp = path.with_suffix(f'.{os.getpid()}.partial')
    torch.save(result, temp)
    temp.replace(path)
    return result


def common_windows(uv, tape, protocol, batch_size=4):
    for i in range(0, len(uv), batch_size):
        seq = uv[i:i+batch_size].cuda()
        pair = tape[i:i+batch_size].cuda()
        h = seq[:,:,:20]
        r = torch.zeros_like(h)
        for j in range(9):
            b, p = pair[:,j].unbind(1)
            y = seq[:,:,20*j+20:20*j+40]
            yield i, j, h, r, b, p, y
            h = y if protocol == 'B' else p
            r = h - b
