"""Deploy a saved corrector or independently profile closed-loop inference."""

import argparse
import json
import os
import time
from pathlib import Path

import h5py
import numpy as np
import torch

from ..core import Native, WINDOW, rollout, sha
from ..evaluate import csv_write
from ..run import read_model


def load(path, native):
    if path is None:
        return None, native.mean, native.std
    receipt = json.loads((path / 'training.json').read_text())
    if sha(path / 'model.pt') != receipt['weight_sha256']:
        raise ValueError(f'Weight checksum mismatch in {path}')
    refs = torch.load(path / 'model.pt', map_location='cpu')
    if refs['family'] == 'amplitude':
        from .amplitude import AmplitudeControl
        model = AmplitudeControl().to(native.mean.device)
        model.load_state_dict(refs['model'])
        model.eval()
    else:
        model = read_model(path, native.mean.device)
    return model, refs['mean'].to(native.mean.device), refs['scale'].to(native.mean.device)


@torch.inference_mode()
def predict(native, args):
    initial = torch.load(args.input, map_location=native.mean.device)
    if initial.ndim != 5 or initial.shape[1:] != (2, WINDOW, 32, 64):
        raise ValueError('Input must be [batch,2,20,32,64] in original velocity units')
    if args.horizon <= 0 or args.horizon % WINDOW:
        raise ValueError('Horizon must be a positive multiple of 20')
    model, mean, scale = load(args.arm, native)
    series = [published.cpu() for _, _, _, published in rollout(
        native, model, initial.float(), args.horizon // WINDOW, mean, scale)]
    torch.save(torch.cat(series, dim=2), args.output)


@torch.inference_mode()
def forward_macs(native, model, initial, mean, scale):
    """Measure executed Conv2d and Linear multiply-accumulates outside timing."""
    counts = []
    hooks = []
    for network in (native, model):
        counts.append([])
        if network is not None:
            for layer in network.modules():
                if isinstance(layer, (torch.nn.Conv2d, torch.nn.Linear)):
                    def count(module, _, output, tally=counts[-1]):
                        tally.append(output.numel() * module.weight[0].numel())

                    hooks.append(layer.register_forward_hook(count))
    try:
        next(rollout(native, model, initial, 1, mean, scale))
    finally:
        for hook in hooks:
            hook.remove()
    return tuple(sum(tally) for tally in counts)


@torch.inference_mode()
def bench_method(native, path, initial):
    windows, repeats = 20, 5
    model, mean, scale = load(path, native)
    n_parameters = sum(p.numel() for p in model.parameters()) if model is not None else 0
    native_macs, correction_macs = forward_macs(native, model, initial, mean, scale)
    deltas = []
    denoising = []
    for frame in rollout(native, model, initial, windows, mean, scale):
        pass
    del frame
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    resident = torch.cuda.memory_allocated()
    hook = native.predictor.net.register_forward_hook(lambda *_: denoising.append(1))
    try:
        before = native.calls
        for _ in range(repeats):
            tick = time.monotonic()
            for frame in rollout(native, model, initial, windows, mean, scale):
                pass
            del frame
            torch.cuda.synchronize()
            deltas.append(1000 * (time.monotonic() - tick) / windows)
    finally:
        hook.remove()
    if native.calls - before != windows * repeats or len(denoising) != 4 * windows * repeats:
        raise RuntimeError('Unexpected sampler or denoising network calls')
    return {
        'additional_parameters': n_parameters, 'batch': len(initial),
        'native_conv_linear_macs_per_window': native_macs,
        'corrector_conv_linear_macs_per_window': correction_macs,
        'windows_per_rollout': windows, 'repetitions': repeats,
        'milliseconds_per_window_median': np.median(deltas),
        'milliseconds_per_window_min': min(deltas), 'milliseconds_per_window_max': max(deltas),
        'cuda_peak_allocated_bytes': torch.cuda.max_memory_allocated(),
        'cuda_resident_allocated_bytes': resident,
        'sampler_calls_per_window': (native.calls - before) / (windows * repeats),
        'denoiser_calls_per_window': len(denoising) / (windows * repeats),
    }


def bench(native, args):
    run_path = args.run
    receipt = json.loads((run_path / 'provenance.json').read_text())
    file = receipt['development'][0]['file']
    start = receipt['config']['development_starts'][0]
    with h5py.File(args.data / file, 'r') as handle:
        array = np.stack([handle[ch][start:start + WINDOW, ::2, ::2] for ch in ('u', 'v')])
    initial = torch.from_numpy(array).float().to(native.mean.device).unsqueeze(0)
    # Warm the device and sampler globally before any timing used in comparisons.
    bench_method(native, None, initial)
    rows = []
    formal = (run_path / 'formal').glob('*/*/training.json')
    controls = (run_path / 'amplitude_control').glob('*/*/training.json')
    for path in sorted([*formal, *controls]):
        info = json.loads(path.read_text())
        rows.append({'arm': info['arm'], 'seed': info['seed'], **bench_method(native, path.parent, initial)})
    rows.insert(0, {'arm': 'Native', 'seed': '', **bench_method(native, None, initial)})
    csv_write(args.output, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    forecast = modes.add_parser('predict')
    forecast.add_argument('input', type=Path)
    forecast.add_argument('output', type=Path)
    forecast.add_argument('--arm', type=Path)
    forecast.add_argument('--horizon', type=int, default=400)
    benchmark = modes.add_parser('bench')
    benchmark.add_argument('run', type=Path)
    benchmark.add_argument('output', type=Path)
    benchmark.add_argument('--data', default=os.environ.get('DIPRED_DATA_ROOT'),
                           type=Path, required='DIPRED_DATA_ROOT' not in os.environ)
    args = parser.parse_args()
    native = Native()
    (predict if args.mode == 'predict' else bench)(native, args)


if __name__ == '__main__':
    main()
