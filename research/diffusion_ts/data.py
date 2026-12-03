"""Reuse DiPred's published disjoint 20-to-20 roles and frozen backbone."""

import io
import json
import tarfile
import time
from pathlib import Path

import torch

from ..residual_20to20.data import HERE as PREVIOUS, digest, load, predict_native
from ..structured_residual.core import Corrector, Native, WINDOW

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / 'protocol.json').read_text())


def save_json(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def sync(device):
    if torch.device(device).type == 'cuda':
        torch.cuda.synchronize(device)


def prepare(data, out, device, role):
    """Regenerate B only from H, and verify source slices against the previous release."""
    path = out / f'{role}.pt'
    receipt = path.with_suffix('.json')
    if path.exists() or receipt.exists():
        if digest(path) != json.loads(receipt.read_text())['cache_sha256']:
            raise ValueError(f'Cache changed: {path}')
        return
    native = Native(device=device)
    block, cases = load(data, role, device)
    prior = PREVIOUS / 'results'
    prior_doc = 'assessment.json' if role == 'assessment' else 'provenance.json'
    expected = json.loads((prior / prior_doc).read_text())['cases' if role == 'assessment' else role]
    if cases != expected:
        raise ValueError(f'RealPDEBench source slices differ from the published release: {role}')
    observed, truth = block.split(WINDOW, dim=2)
    sync(device)
    started = time.perf_counter()
    base = predict_native(native, observed.contiguous())
    sync(device)
    native_seconds = time.perf_counter() - started
    temporary = path.with_suffix('.tmp')
    torch.save({'observed': observed.cpu().contiguous(), 'base': base.cpu().contiguous(),
                'truth': truth.cpu().contiguous()}, temporary)
    temporary.replace(path)
    save_json(receipt, {'cache_sha256': digest(path), 'cases': cases, 'native': native.provenance(),
                        'native_batches': native.calls, 'native_seconds': native_seconds})


def read_cache(out, device, role):
    path = out / f'{role}.pt'
    receipt = json.loads(path.with_suffix('.json').read_text())
    if receipt['cache_sha256'] != digest(path):
        raise ValueError(f'Cache changed: {path}')
    values = torch.load(path, map_location=device)
    return values['observed'], values['base'], values['truth'], receipt['cases']


def load_simple(seed, device):
    archive = PREVIOUS / 'results/models.tar.gz'
    shipped = json.loads(archive.with_name('manifest.json').read_text())['archives'][archive.name]
    if digest(archive) != shipped['sha256']:
        raise ValueError('Published model archive changed')
    name = f'trained/{seed}/C0/model.pt'
    with tarfile.open(archive) as members:
        payload = members.extractfile(name).read()
    from hashlib import sha256
    checksum = sha256(payload).hexdigest()
    if checksum != shipped['members'][name]:
        raise ValueError('Published SimpleRes weights changed')
    state = torch.load(io.BytesIO(payload), map_location=device)
    if state['family'] != 'C':
        raise ValueError('Expected original C0 family')
    model = Corrector('C').to(device).eval().requires_grad_(False)
    model.load_state_dict(state['model'])
    return model, state['mean'], state['scale'], checksum
