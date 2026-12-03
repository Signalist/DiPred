"""Fixed protocol and verified inputs from the published DY experiment."""
import csv
import os
from pathlib import Path

import torch
from reliability.backbone import configure
from ..dy_residual.data import digest, read_json, save_json, read_cache
from ..dy_residual.train import load_model

ROOT = Path(__file__).resolve().parent
OUT = Path(os.environ.get('DY_FEEDBACK_OUT', ROOT / 'results'))
OUT.mkdir(exist_ok=True, parents=True)
PRIOR = Path(os.environ.get('DY_PRIOR', '.cache/dy-residual'))
RELEASE = ROOT.parent / 'dy_residual/results'
SEEDS = [42, 7, 109]
SCHEDULE = [0, 5, 10, 15]


def setup():
    configure()
    torch.use_deterministic_algorithms(True)


def cache(role):
    values, receipt = read_cache(PRIOR, role, 'cuda')
    expected = read_json(RELEASE / f'cache-{role}.json')
    assert receipt['cases'] == expected['cases']
    for key in ('checkpoint_sha256','native_code_sha256','initial_noise_multiplier','sampler_seed'):
        assert receipt['native'][key] == expected['native'][key]
    return values, receipt['cases']


def source(seed, method, phase='formal', fixed=None):
    directory = PRIOR / phase / str(seed)
    receipt = read_json(RELEASE / phase / str(seed) / 'fit.json')
    if method == 'stage-B':
        name, checksum = method, receipt['stage_B']['checkpoint_sha256']
    else:
        arm = receipt['methods'][method]
        name = arm['selected'] if fixed is None else f'{method}-{fixed}'
        checksum = next(x['sha256'] for x in arm['candidates'] if x['name'] == name)
    path = directory / (name + '.pt')
    if phase == 'pilot' and not path.exists() and method == 'stage-B':
        path = ROOT / 'pilot-stage-B.pt'
    assert digest(path) == checksum
    return load_model(path, method, 'cuda')


def write(name, rows):
    with (OUT / name).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
