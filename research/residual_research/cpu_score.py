"""Score frozen 20-to-20 weights on cached physical backbone fields with CPU workers."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from research.residual_20to20.data import digest
from research.residual_20to20.run import load_model
from research.structured_residual.core import SOURCE_PROTOCOL, configure, correction

STATE = {}


def models(weight_dir, device):
    freeze = json.loads((weight_dir / 'freeze.json').read_text())
    if digest(weight_dir / 'protocol.json') != freeze['protocol_sha256']:
        raise ValueError('Changed ablation protocol')
    result = {}
    for name, sha256 in freeze['weights'].items():
        path = weight_dir / (name + '.pt')
        if digest(path) != sha256:
            raise ValueError(f'Changed ablation weight: {name}')
        result[name] = load_model(path, device)
    return result


def initialize(weights, threads):
    torch.set_num_threads(threads)
    STATE['models'] = models(weights, 'cpu')


def load_record(record, cache, data):
    name = Path(record['file']).with_suffix('.npz')
    path = cache / 'historical-test' / name
    with np.load(path) as saved:
        source = json.loads(str(saved['metadata']))
        starts = saved['starts']
        pred = saved['base']
    if not np.array_equal(starts, np.arange(record['frames'] - 39)) or pred.shape != (len(starts), 2, 20, 32, 64):
        raise ValueError(f'Unexpected test cache layout: {path}')
    for key, value in record.items():
        if source[key] != value:
            raise ValueError(f'Unexpected source protocol: {path}/{key}')
    with h5py.File(data / record['file'], 'r') as stream:
        fields = np.stack([stream[key][:, ::2, ::2] for key in ('u', 'v')])
    if hashlib.sha256(fields.tobytes()).hexdigest() != source['downsampled_sha256']:
        raise ValueError(f'Changed source fields: {path}')
    return torch.from_numpy(starts), torch.from_numpy(pred), torch.from_numpy(fields).float()


@torch.no_grad()
def one_batch(weights, starts, fields, base):
    offsets = torch.arange(40, device=starts.device)
    history, truth = fields[:, starts[:, None] + offsets].transpose(0, 1).split(20, dim=2)
    rows = {}
    for name, (model, mean, scale) in weights.items():
        estimate = correction(model, history, history, base, mean, scale)
        error = ((base + estimate - truth).square().mean((-2, -1))).transpose(1, 2)
        rows[name] = error.cpu().numpy()
    return rows


def score_one(args):
    record, cache, raw, out = args
    starts, base, fields = load_record(record, cache, raw)
    parts = {name: [] for name in STATE['models']}
    for ids, pred in zip(starts.split(48), base.split(48)):
        for key, values in one_batch(STATE['models'], ids, fields, pred).items():
            parts[key].append(values)
    path = out / Path(record['file']).with_suffix('.npz')
    with path.with_suffix('.tmp').open('wb') as stream:
        np.savez_compressed(stream, starts=starts.numpy(),
                            **{name: np.concatenate(values) for name, values in parts.items()})
    path.with_suffix('.tmp').replace(path)
    return path.name, len(starts)


def parity(record, cache, raw, weights, output):
    configure()
    starts, base, fields = load_record(record, cache, raw)
    ids = torch.tensor([0, len(starts)//2, len(starts)-1])
    args = starts[ids], fields, base[ids]
    gpu = one_batch(models(weights, 'cuda'), *(item.cuda() for item in args))
    cpu = one_batch(models(weights, 'cpu'), *args)
    errors = {k: float(np.max(np.abs(v - gpu[k]))) for k, v in cpu.items()}
    if max(errors.values()) > 2e-7:
        raise ValueError(f'CPU/GPU MSE parity failed: {errors}')
    receipt = {'file': record['file'], 'origins': starts[ids].tolist(), 'models': len(cpu),
               'lead_count': 20, 'cpu_gpu_mse_max_abs_error': errors,
               'shared_base_cache': True}
    output.write_text(json.dumps(receipt, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache', type=Path)
    parser.add_argument('weights', type=Path)
    parser.add_argument('data', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--parity', action='store_true')
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--threads', type=int, default=8)
    args = parser.parse_args()
    records = json.loads(SOURCE_PROTOCOL.read_text())['records']['test']
    if args.parity:
        parity(records[0], args.cache, args.data, args.weights, args.output)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    tasks = [(row, args.cache, args.data, args.output) for row in records]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize,
                             initargs=(args.weights,args.threads)) as pool:
        for name, count in pool.map(score_one, tasks):
            print(name, count, flush=True)


if __name__ == '__main__':
    main()
