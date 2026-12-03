"""Round-two protocol, pinned to the published real-field caches."""
import hashlib
import os
from pathlib import Path

import torch

from reliability.backbone import configure
from ..dy_residual.data import digest, read_cache, read_json

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / 'dy_residual/results'
CACHE = Path(os.environ.get('DY_CACHE', '.cache/dy-residual'))
OUT = Path(os.environ.get('DY_RUN', '.cache/dy-state'))
CFG = read_json(HERE / 'protocol.json')
DEVICE = CFG['device']
ARMS = ('SimpleRes', 'B-single', 'B-loop', 'noB-single', 'noB-loop')


def setup():
    configure()
    torch.use_deterministic_algorithms(True)
    OUT.mkdir(parents=True, exist_ok=True)


def schedule(arm):
    return None if arm == 'SimpleRes' else CFG[arm.split('-')[-1]]


def dataset(protocol, role):
    original = role if protocol == 'cross' else 'fit'
    values, receipt = read_cache(CACHE, original, DEVICE)
    assert receipt['cache_sha256'] == read_json(OLD / f'cache-{original}.json')['cache_sha256']
    cases = receipt['cases']
    if protocol == 'cross':
        return values, cases
    # Draw whole trajectories by a fixed hash within each nominal Re stratum.
    membership = {}
    for group in sorted(set(c['group'] for c in cases)):
        files = {c['file'] for c in cases if c['group'] == group}
        ordered = sorted(files, key=lambda f: hashlib.sha256((CFG['same_re_split_salt'] + f).encode()).digest())
        assert len(ordered) >= 3
        membership.update({f: part for f, part in zip(ordered, ['selection','assessment'] + ['fit']*(len(files)-2))})
    indices = [i for i,c in enumerate(cases) if membership[c['file']] == role]
    return tuple(x[indices] for x in values), [cases[i] for i in indices]


def old_weight(seed, name):
    path = CACHE / 'formal' / str(seed) / f'{name}.pt'
    receipt = read_json(OLD / 'formal' / str(seed) / 'fit.json')
    if name in ('stage-A','stage-B'):
        expected = receipt[name.replace('-','_')]['checkpoint_sha256']
    else:
        expected = next(r['sha256'] for arm in receipt['methods'].values()
                        for r in arm['candidates'] if r['name'] == name)
    assert digest(path) == expected
    return path
