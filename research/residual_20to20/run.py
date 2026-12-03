"""Fit and score matched residual correctors for a single 20-to-20 prediction."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from ..structured_residual.analysis.replay import forward_macs
from ..structured_residual.core import Native, WINDOW, correction
from ..structured_residual.run import save_json
from ..structured_residual.spectrum import describe, similarities
from .data import CFG, HERE, digest, load, predict_native, roles
from .forecast import ARMS, TRAINING, parameterized
from .models import Codec, pack, project
from .train import calibrate, fit_stage, optimizer, trainable


def members():
    return {f'{seed}/{arm}' for seed in CFG['seeds'] for arm in ARMS}


def dependencies():
    paths = sorted((*HERE.glob('*.py'), *HERE.glob('*.json')))
    return {p.name: digest(p) for p in paths if p.name not in ('results.py','test_protocol.py')}


def fit_codec(root, variant, residual, seed, steps):
    path = root / 'codec' / str(seed) / f'{variant}.pt'
    mark = path.with_suffix('.json')
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    codec = Codec(variant).to(residual.device)
    if mark.exists():
        if digest(path) != json.loads(mark.read_text())['sha256']:
            raise ValueError(f'Changed codec: {path}')
        codec.load_state_dict(torch.load(path, map_location=residual.device))
    else:
        opt = torch.optim.AdamW(trainable(codec), lr=0.0008)
        draw = torch.Generator().manual_seed(seed + 281)
        history = []
        for i in range(steps):
            x = residual[torch.randint(len(residual), (48,), generator=draw).to(residual.device)]
            z = codec.encode(x)
            full = (codec.decode(z) - x).square().mean()
            low = (codec.decode(project(z, differentiate=variant != 'random')) - x).square().mean()
            opt.zero_grad(set_to_none=True)
            (full + 0.5 * low).backward()
            torch.nn.utils.clip_grad_norm_(trainable(codec), 5., error_if_nonfinite=True)
            opt.step()
            if i == 0 or (i + 1) % 100 == 0 or i + 1 == steps:
                history.append({'step': i + 1, 'full': full.item(), 'rank4': low.item()})
        torch.save(codec.state_dict(), path)
        save_json(mark, {'trace': history, 'sha256': digest(path)})
    return codec.eval().requires_grad_(False)


@torch.no_grad()
def error(model, initial, base, target, mean, scale):
    parts = []
    for x,b,y in zip(initial.split(12), base.split(12), target.split(12)):
        forecast = b + correction(model, x, x, b, mean, scale)
        parts.append((forecast - y).square().mean((-2, -1)).transpose(1, 2).cpu().numpy())
    return np.concatenate(parts)


def fit(args):
    root = args.out
    root.mkdir(parents=True, exist_ok=True)
    native = Native()
    device = native.mean.device
    train, train_cases = load(args.data, 'fit', device)
    valid, valid_cases = load(args.data, 'selection', device)
    fit_in, fit_y = train.split(WINDOW, dim=2)
    val_in, val_y = valid.split(WINDOW, dim=2)
    mean = train.mean((0, 2, 3, 4), keepdim=True)
    scale = train.std((0, 2, 3, 4), keepdim=True)
    fit_base, val_base = predict_native(native, fit_in), predict_native(native, val_in)
    residual = fit_y - fit_base
    val_residual = val_y - val_base
    reference = residual.square().mean().sqrt().item()
    cache = (fit_in, fit_in, fit_base, residual / scale, torch.arange(len(fit_in), device=device))
    meta = {'source_sha256': dependencies(), 'native': native.provenance(), 'fit': train_cases,
            'selection': valid_cases, 'observed': WINDOW, 'forecast': WINDOW, 'steps': CFG,
            'native_batch_calls_for_fit_and_selection': native.calls,
            'assessment_visibility': 'historical; distinct from this run fit and selection'}
    provenance = root / 'provenance.json'
    if provenance.exists():
        before = json.loads(provenance.read_text())
        before['native']['run_git_head'] = meta['native']['run_git_head']
        if meta != before:
            raise ValueError('This directory contains a different 20-to-20 run')
    else:
        save_json(provenance, meta)
    for name, value in [('fit_residual', residual), ('selection_residual', val_residual)]:
        path = root / f'{name}.pt'
        if not path.exists():
            temporary = path.with_suffix('.tmp')
            torch.save(value.cpu().contiguous(), temporary)
            temporary.replace(path)
    wsteps, csteps, asteps = ((2, 2, 2) if args.smoke else
                             (CFG['warmup_steps'], CFG['corrector_steps'], CFG['codec_steps']))
    packed = pack(residual.transpose(1, 2).flatten(0, 1)) / reference
    seeds = CFG['seeds'][:1] if args.smoke else CFG['seeds']
    for seed in seeds:
        codecs = {kind: fit_codec(root, kind, packed, seed, asteps) for kind in ('reconstruction', 'random')}
        for arm, (family, kind_codec, coords, kind, shuffle, spectral) in ARMS.items():
            dest = root / 'trained' / str(seed) / arm
            dest.mkdir(parents=True, exist_ok=True)
            receipt = dest / 'training.json'
            weight = dest / 'model.pt'
            if receipt.exists():
                if digest(weight) != json.loads(receipt.read_text())['weights_sha256']:
                    raise ValueError(f'Changed weight: {weight}')
                continue
            actual = 'reconstruction' if kind_codec == 'learned' else kind_codec
            encoder = codecs.get(actual)
            torch.manual_seed(seed)
            model = parameterized(family, actual, scale, reference, 'none').to(device)
            if family == 'Z' and encoder is not None:
                model.codec.load_state_dict(encoder.state_dict())
            opt = optimizer(model)
            warm = root / 'warmup' / str(seed) / f'{family}-{actual if family == "Z" else "shared"}.pt'
            warm.parent.mkdir(parents=True, exist_ok=True)
            start = time.monotonic()
            if not warm.exists():
                trace = fit_stage(model, opt, cache, mean, scale, seed, wsteps)
                torch.save({'model': model.state_dict(), 'opt': opt.state_dict(), 'trace': trace}, warm)
            state = torch.load(warm, map_location=device)
            model.load_state_dict(state['model'])
            opt.load_state_dict(state['opt'])
            if family == 'Z':
                model.spectral = spectral
            strength, audit = 0., None
            if kind:
                ratio = TRAINING['subspace_gradient_ratio' if kind == 'sub' else 'mode_gradient_ratio']
                ratio = TRAINING['original_recurrent_gradient_ratios'].get(arm, ratio)
                strength, audit = calibrate(model, cache, mean, scale, seed + 1103, coords, kind,
                                            encoder, reference, shuffle, ratio)
            trace = fit_stage(model, opt, cache, mean, scale, seed + 1103, csteps, coords, kind,
                              encoder, reference, shuffle, strength)
            mse = error(model.eval(), val_in, val_base, val_y, mean, scale).mean(dtype=np.float64)
            torch.save({'model': model.state_dict(), 'family': family, 'codec': actual, 'spectral': spectral,
                        'rms': reference, 'mean': mean.cpu(), 'scale': scale.cpu()}, weight)
            save_json(receipt, {'weights_sha256': digest(weight), 'warm_sha256': digest(warm),
                                'selection_mse20': mse.item(), 'lambda': strength, 'calibration': audit,
                                'training': trace, 'steps': csteps, 'warmup_steps': wsteps,
                                'parameter_count': sum(p.numel() for p in model.parameters()),
                                'seconds': time.monotonic() - start})
            print('fit', seed, arm, mse, flush=True)
    if not args.smoke:
        keys = sorted(members())
        checkpoints = {key: digest(root / 'trained' / key / 'model.pt') for key in keys}
        codecs = {str(p.relative_to(root)): digest(p) for p in sorted((root / 'codec').glob('*/*.pt'))}
        save_json(root / 'freeze.json', {'weights': checkpoints, 'codecs': codecs,
                                         'provenance_sha256': digest(provenance)})


def load_model(path, device):
    saved = torch.load(path, map_location=device)
    model = parameterized(saved['family'], saved['codec'], saved['scale'], saved['rms'], saved['spectral']).to(device)
    model.load_state_dict(saved['model'])
    return model.eval(), saved['mean'], saved['scale']


@torch.no_grad()
def representation(root, residual):
    device = residual.device
    x = pack(residual.transpose(1, 2).flatten(0, 1))
    reference = torch.load(root / 'fit_residual.pt', map_location=device).square().mean().sqrt()
    x = x / reference
    diag = {}
    current = torch.arange(WINDOW - 1, device=device)
    displaced = (current + 7) % WINDOW
    for seed in CFG['seeds']:
        for name in ('raw', 'reconstruction', 'random'):
            codec = Codec(name).to(device).eval()
            if name != 'raw':
                path = root / 'codec' / str(seed) / f'{name}.pt'
                codec.load_state_dict(torch.load(path, map_location=device))
            z = torch.cat([codec.encode(chunk) for chunk in x.split(160)])
            p = torch.cat([project(chunk) for chunk in z.split(160)])
            prefix = f'{seed}_{name}'
            for label, input_ in [('rank4', p), ('full', z)]:
                recon = torch.cat([codec.decode(v) for v in input_.split(160)])
                diag[f'{prefix}_{label}_mse'] = ((recon - x).square().mean((1, 2, 3)) * reference.square()
                                                  ).reshape(-1, WINDOW).cpu().numpy()
            q, spectral = describe(z, patch=1, stride=1, k=CFG['rank'])
            q = q.unflatten(0, (-1, WINDOW))
            diag[f'{prefix}_energy'] = spectral['energy'].unflatten(0, (-1, WINDOW)).cpu().numpy()
            for metric, individual in [('subspace', False), ('mode', True)]:
                passed = spectral['mode_ok' if individual else 'sub_ok'].unflatten(0, (-1, WINDOW))
                common = passed[:, current] & passed[:, current + 1] & passed[:, displaced]
                for label, endpoint in [('adjacent', current + 1), ('shuffled', displaced)]:
                    sim = similarities(q[:, current], q[:, endpoint], individual)
                    diag[f'{prefix}_{metric}_{label}'] = torch.where(common, sim, float('nan')).cpu().numpy()
    np.savez_compressed(root / 'representation.npz', **diag)


def assess(args):
    root = args.out
    freeze = json.loads((root / 'freeze.json').read_text())
    provenance = root / 'provenance.json'
    if digest(provenance) != freeze['provenance_sha256'] or dependencies() != json.loads(provenance.read_text())['source_sha256']:
        raise ValueError('The frozen training inputs changed')
    if set(freeze['weights']) != members():
        raise ValueError('Missing matched correctors')
    for key, value in freeze['weights'].items():
        if digest(root / 'trained' / key / 'model.pt') != value:
            raise ValueError(f'Unexpected corrector weights: {key}')
    if len(freeze['codecs']) != 2 * len(CFG['seeds']) or any(digest(root / p) != h for p, h in freeze['codecs'].items()):
        raise ValueError('Unexpected fitted codec weights')
    native = Native()
    x, cases = load(args.data, 'assessment', native.mean.device)
    initial, target = x.split(WINDOW, dim=2)
    base = predict_native(native, initial)
    save_json(root / 'assessment.json', {'cases': cases, 'freeze_sha256': digest(root / 'freeze.json'),
              'backbone_calls_to_form_base': native.calls, 'targets_only_used_in_scoring': True,
              'historical': 'original development trajectories used by earlier work'})
    torch.save((target - base).cpu().contiguous(), root / 'assessment_residual.pt')
    errors = {'Native': error(None, initial, base, target, None, None)}
    counts = {}
    native_mac, _ = forward_macs(native, None, initial[:1], None, None)
    for seed in CFG['seeds']:
        for arm in ARMS:
            model, mean, scale = load_model(root / 'trained' / str(seed) / arm / 'model.pt', native.mean.device)
            key = f'{seed}/{arm}'
            errors[key] = error(model, initial, base, target, mean, scale)
            tic = time.monotonic()
            with torch.no_grad():
                for _ in range(12):
                    correction(model, initial[:1], initial[:1], base[:1], mean, scale)
                torch.cuda.synchronize()
            elapsed_ms = (time.monotonic() - tic) * 1000 / 12
            _, mac = forward_macs(native, model, initial[:1], mean, scale)
            counts[key] = {'corrector_conv_linear_macs': mac, 'backbone_conv_linear_macs': native_mac,
                           'eigendecompositions_32x32': WINDOW if ARMS[arm][-1] != 'none' else 0,
                           'corrector_ms': elapsed_ms}
    save_json(root / 'compute.json', counts)
    np.savez_compressed(root / 'mse.npz', **errors)
    representation(root, target - base)
    print('assessment complete', len(cases), len(errors), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('fit', 'assess'))
    parser.add_argument('out', type=Path)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--data', type=Path, default=os.environ.get('DIPRED_DATA_ROOT'),
                        required='DIPRED_DATA_ROOT' not in os.environ)
    args = parser.parse_args()
    (fit if args.mode == 'fit' else assess)(args)
