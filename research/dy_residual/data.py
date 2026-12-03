"""Verified caches and the published single-window DiPred protocol."""

import hashlib
import io
import json
import tarfile
import time
from pathlib import Path

import torch

from ..residual_20to20.data import HERE as PDF, digest, load, predict_native, roles
from ..structured_residual.core import Corrector, Native, WINDOW

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / 'protocol.json').read_text())
PRIOR = PDF / 'results'


def read_json(path):
    return json.loads(path.read_text())


def save_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def save_torch(path, value):
    temporary = path.with_suffix('.tmp')
    torch.save(value, temporary)
    temporary.replace(path)


def sync(device):
    if torch.device(device).type == 'cuda':
        torch.cuda.synchronize(device)


def published_cases(role):
    if role == 'assessment':
        return read_json(PRIOR / 'assessment.json')['cases']
    return read_json(PRIOR / 'provenance.json')[role]


def check_roles():
    splits = roles()
    for field in ('file', 'group'):
        assigned = [set(row[field] for row in rows) for rows in splits.values()]
        if len(set.union(*assigned)) != sum(map(len, assigned)):
            raise ValueError(f'Overlapping split field {field}')


def prepare(out, root, role, device):
    """Cache a real frozen forward on H; Y is saved solely for supervision/scoring."""
    file = out / f'cache-{role}.pt'
    if file.exists() and file.with_suffix('.json').exists():
        _, receipt = read_cache(out, role, 'cpu')
        return receipt

    check_roles()
    block, cases = load(root, role, device)
    if cases != published_cases(role):
        raise ValueError(f'Source windows differ from the published pdf split: {role}')
    history, truth = (x.contiguous() for x in block.split(WINDOW, dim=2))
    native = Native(device=device)
    sync(device)
    start = time.perf_counter()
    base = predict_native(native, history)
    sync(device)
    receipt = {
        'role': role, 'cases': cases, 'native_batches': native.calls,
        'native_seconds': time.perf_counter() - start, 'native': native.provenance(),
        'field_shape': list(history.shape), 'physical_channels': ['u', 'v'],
    }
    save_torch(file, (history.cpu(), base.cpu(), truth.cpu()))
    receipt['cache_sha256'] = digest(file)
    save_json(file.with_suffix('.json'), receipt)
    print('prepared', role, len(cases), receipt['cache_sha256'], flush=True)
    return receipt


def read_cache(out, role, device):
    file = out / f'cache-{role}.pt'
    receipt = read_json(file.with_suffix('.json'))
    if receipt['cache_sha256'] != digest(file) or receipt['cases'] != published_cases(role):
        raise ValueError(f'Invalid cache for {role}')
    return torch.load(file, map_location=device), receipt


def pilot_rows(cases, role):
    config = CFG['pilot']
    start = config[f'{role}_start']
    selected = []
    counts = {}
    for index, case in enumerate(cases):
        group = case['group']
        count = counts.get(group, 0)
        limit = config['fit_trajectories_per_re'] if role == 'fit' else len(cases)
        if case['start'] == start and count < limit:
            selected.append(index)
            counts[group] = count + 1
    return selected


def normalization(history, truth):
    # Same fit-only physical channel statistics as the published C0.
    fields = torch.cat((history, truth), dim=2)
    dims = (0, 2, 3, 4)
    return fields.mean(dims, keepdim=True), fields.std(dims, keepdim=True)


def normalized(values, mean, scale):
    history, base, truth = values
    return (history - mean) / scale, (base - mean) / scale, (truth - base) / scale


def published_simple(seed, device):
    archive = PRIOR / 'models.tar.gz'
    manifest = read_json(PRIOR / 'manifest.json')['archives'][archive.name]
    if digest(archive) != manifest['sha256']:
        raise ValueError('Published SimpleRes archive digest mismatch')
    name = f'trained/{seed}/C0/model.pt'
    with tarfile.open(archive) as members:
        raw = members.extractfile(name).read()
    checksum = hashlib.sha256(raw).hexdigest()
    if checksum != manifest['members'][name]:
        raise ValueError('Published SimpleRes checkpoint digest mismatch')
    state = torch.load(io.BytesIO(raw), map_location=device)
    if state['family'] != 'C':
        raise ValueError('Expected published C0')
    model = Corrector('C').to(device)
    model.load_state_dict(state['model'])
    return model.eval(), state['mean'], state['scale'], checksum


def protocol_hashes():
    files = ('protocol.json', 'model.py', 'data.py', 'train.py', 'evaluate.py')
    return {name: digest(HERE / name) for name in files if (HERE / name).is_file()}
