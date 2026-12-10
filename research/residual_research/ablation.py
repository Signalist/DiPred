"""Matched 20-to-20 SimpleRes ablation with training-only structure losses."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from research.residual_20to20.data import CFG, digest
from research.residual_20to20.forecast import parameterized
from research.residual_20to20.run import error, load_model
from research.residual_20to20.train import optimizer
from research.structured_residual.core import correction
from research.structured_residual.spectrum import patch_matrix, regularizer
from research.structured_residual.train import batches, gradient_norm
from research.structured_residual.core import configure


RATIOS = (.03, .12, .48)
ARMS = {'B': (0., 0.)}
for arm, active in [('C', (1, 0)), ('D', (0, 1)), ('E', (1, 1))]:
    for ratio in RATIOS:
        ARMS[f'{arm}-{ratio:.2f}'] = tuple(ratio * flag for flag in active)


def fractions(field):
    matrix = patch_matrix(field.transpose(1, 2))
    gram = matrix @ matrix.transpose(-1, -2)
    powers = torch.linalg.eigvalsh(gram).flip(-1).clamp_min(0)
    return powers / powers.sum(-1, keepdim=True).clamp_min(1e-12)


def objective(model, ids, data, mean, scale, enabled):
    history, base, residual, spectral_target = (item[ids] for item in data)
    delta = correction(model, history, history, base, mean, scale)
    mse = ((delta - residual) / scale).square().mean()
    losses, coverage = {}, {}
    if enabled[0]:
        # Compare the ordered normalized singular values, up to a small norm floor.
        spectral = (fractions(delta) + 1e-8).sqrt()
        losses['singular'] = (spectral - spectral_target).square().sum(-1).mean()
    if enabled[1]:
        edges = torch.arange(delta.size(2), device=delta.device)
        losses['subspace'], coverage['subspace_edges'] = regularizer(delta, 'sub', edges)
    return mse, losses, coverage


def calibrate(model, data, mean, scale, seed):
    result = []
    for ids in batches(seed + 1103 + 551, len(data[0]), 8):
        mse, losses, coverage = objective(model, ids.to(mean.device), data, mean, scale, (True, True))
        params = tuple(model.parameters())
        result.append({name: float(gradient_norm(torch.autograd.grad(value, params, retain_graph=True)))
                       for name, value in {'data': mse, **losses}.items()})
        result[-1].update({name: float(value) for name, value in coverage.items()})
    mean_grad = {name: float(np.mean([row[name] for row in result])) for name in result[0]}
    if any(not np.isfinite(value) or value <= 1e-12 for value in mean_grad.values()):
        raise ValueError(f'Invalid training-only calibration: {mean_grad}')
    return mean_grad, result


def fit_stage(model, opt, data, mean, scale, seed, steps, weights):
    enabled = tuple(bool(weights.get(name)) for name in ('singular', 'subspace'))
    trace, block = [], []
    for i, ids in enumerate(batches(seed, len(data[0]), steps), 1):
        opt.zero_grad(set_to_none=True)
        mse, losses, coverage = objective(model, ids.to(mean.device), data, mean, scale, enabled)
        loss = mse + sum(weights[name] * item for name, item in losses.items())
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        block.append({name: value.detach() for name, value in
                      {'data': mse, 'clipped_from': grad, **losses, **coverage}.items()})
        opt.step()
        if i % 100 == 0 or i == steps:
            trace.append({'step': i, **{name: float(torch.stack([row[name] for row in block]).mean())
                                       for name in block[0]}})
            block = []
    return trace


def fit(args):
    configure()
    args.output.mkdir(parents=True, exist_ok=True)
    audit = args.cache / 'replay_audit.json'
    if not audit.exists():
        raise RuntimeError('Complete the aligned replay audit before training')
    fit_data = torch.load(args.cache / 'fit.pt', map_location='cuda')
    selection = torch.load(args.cache / 'selection.pt', map_location='cuda')
    train = torch.cat([fit_data['history'], fit_data['truth']], dim=2)
    mean = train.mean((0, 2, 3, 4), keepdim=True)
    scale = train.std((0, 2, 3, 4), keepdim=True)
    residual = fit_data['truth'] - fit_data['base']
    rms = float(residual.square().mean().sqrt())
    data = (fit_data['history'], fit_data['base'], residual, (fractions(residual) + 1e-8).sqrt())
    receipt = {'audit_sha256': digest(audit), 'fit_sha256': digest(args.cache / 'fit.pt'),
               'selection_sha256': digest(args.cache / 'selection.pt'),
               'seeds': CFG['seeds'], 'arms': ARMS, 'source_sha256': digest(Path(__file__)),
               'warmup_steps': CFG['warmup_steps'], 'fit_steps': CFG['corrector_steps']}
    protocol = args.output / 'protocol.json'
    if protocol.exists() and json.loads(protocol.read_text()) != json.loads(json.dumps(receipt)):
        raise ValueError('Output holds a different protocol')
    protocol.write_text(json.dumps(receipt, indent=2) + '\n')
    for seed in CFG['seeds']:
        torch.manual_seed(seed)
        model = parameterized('C', None, scale, rms, 'none').cuda()
        opt = optimizer(model)
        warm_path = args.output / f'warm-{seed}.pt'
        if not warm_path.exists():
            trace = fit_stage(model, opt, data, mean, scale, seed, CFG['warmup_steps'], {})
            torch.save({'model': model.state_dict(), 'optimizer': opt.state_dict(), 'trace': trace}, warm_path)
        warm = torch.load(warm_path, map_location='cuda')
        model.load_state_dict(warm['model'])
        measured, calibration = calibrate(model, data, mean, scale, seed)
        for arm, ratio in ARMS.items():
            name = f'{seed}-{arm}'
            path = args.output / f'{name}.pt'
            done = path.with_suffix('.json')
            if done.exists() and json.loads(done.read_text())['weight_sha256'] == digest(path):
                continue
            model.load_state_dict(warm['model'])
            opt.load_state_dict(torch.load(warm_path, map_location='cuda')['optimizer'])
            weights = {loss: r * measured['data'] / measured[loss]
                       for loss, r in zip(('singular', 'subspace'), ratio) if r}
            trace = fit_stage(model, opt, data, mean, scale, seed + 1103, CFG['corrector_steps'], weights)
            model.eval()
            mse = error(model, selection['history'], selection['base'], selection['truth'], mean, scale)
            torch.save({'model': model.state_dict(), 'family': 'C', 'codec': None, 'spectral': 'none',
                        'rms': rms, 'mean': mean.cpu(), 'scale': scale.cpu()}, path)
            done.write_text(json.dumps({'weight_sha256': digest(path), 'warm_sha256': digest(warm_path),
                                        'selection_mse': float(mse.mean(dtype=np.float64)), 'trace': trace,
                                        'coefficients': weights, 'calibration': calibration,
                                        'parameter_count': sum(p.numel() for p in model.parameters())},
                                       indent=2) + '\n')
            print(seed, arm, float(mse.mean()), flush=True)
    freeze = {'protocol_sha256': digest(protocol), 'weights': {
        f'{seed}-{arm}': digest(args.output / f'{seed}-{arm}.pt') for seed in CFG['seeds'] for arm in ARMS}}
    (args.output / 'freeze.json').write_text(json.dumps(freeze, indent=2) + '\n')


@torch.no_grad()
def evaluate(args):
    import h5py
    configure()
    frozen = json.loads((args.output / 'freeze.json').read_text())
    if digest(args.output / 'protocol.json') != frozen['protocol_sha256']:
        raise ValueError('Protocol changed after the weights were frozen')
    models = {}
    for name, sha256 in frozen['weights'].items():
        path = args.output / (name + '.pt')
        if digest(path) != sha256:
            raise ValueError(f'Weight changed: {name}')
        models[name] = load_model(path, 'cuda')
    dest = args.output / 'scores'
    dest.mkdir(exist_ok=True)
    for path in sorted((args.cache / 'historical-test').glob('*.npz')):
        target = dest / path.name
        with np.load(path) as source:
            starts = torch.as_tensor(source['starts'], device='cuda')
            base = torch.as_tensor(source['base'], device='cuda')
            metadata = json.loads(str(source['metadata']))
        with h5py.File(args.data / metadata['file'], 'r') as stream:
            fields = np.stack([stream[key][:, ::2, ::2] for key in ('u', 'v')])
        import hashlib
        if hashlib.sha256(fields.tobytes()).hexdigest() != metadata['downsampled_sha256']:
            raise ValueError(f'HDF5 changed: {metadata["file"]}')
        fields = torch.as_tensor(fields, device='cuda', dtype=torch.float32)
        offsets = torch.arange(40, device='cuda')
        parts = {name: [] for name in models}
        for s, b in zip(starts.split(48), base.split(48)):
            history, truth = fields[:, s[:, None] + offsets].transpose(0, 1).split(20, dim=2)
            for name, (model, mean, scale) in models.items():
                delta = correction(model, history, history, b, mean, scale)
                mse = ((b + delta - truth).square().mean((-2, -1))).transpose(1, 2)
                parts[name].append(mse.cpu().numpy())
        np.savez_compressed(target, starts=starts.cpu().numpy(),
                            **{name: np.concatenate(values) for name, values in parts.items()})
        print(path.name, len(starts), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('fit', 'evaluate'))
    parser.add_argument('cache', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--data', type=Path)
    args = parser.parse_args()
    (fit if args.mode == 'fit' else evaluate)(args)


if __name__ == '__main__':
    main()
