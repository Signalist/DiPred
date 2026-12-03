"""Freeze the validation decisions, then score the existing assessment trajectories."""

import argparse
import csv
import json
import time
from pathlib import Path

import torch
from torch import nn

from ..structured_residual.core import Native, correction
from ..structured_residual.analysis.replay import forward_macs
from .data import CFG, HERE, digest, load_simple, prepare, read_cache, save_json, sync
from .model import per_case_mse, times
from .run import load_joint, paths, predict, variant_options


def write_csv(path, rows):
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def freeze(out, variants):
    files = {}
    for variant in variants:
        for seed in CFG['training_seeds']:
            path = out / f'{variant}-{seed}-lock.json'
            chosen = json.loads(path.read_text())
            model = out / chosen['path']
            expected = {'model_sha256': digest(model),
                        'protocol_sha256': digest(HERE / 'protocol.json'),
                        'selection_data_sha256': digest(out / 'selection.json')}
            if any(chosen[key] != checksum for key, checksum in expected.items()):
                raise ValueError(f'Validation inputs changed for {path.name}')
            files[path.name] = digest(path)
            files[model.name] = digest(model)
    path = out / 'freeze.json'
    frozen = {'variants': variants, 'files': files,
              'implementation': {name: digest(HERE / name) for name in
                                 ('model.py', 'data.py', 'run.py', 'assessment.py', 'protocol.json')},
              'assessment': 'historical development trajectories, held out from this study'}
    if path.exists() and json.loads(path.read_text()) != frozen:
        raise ValueError('Assessment decisions are already frozen in this run directory')
    save_json(path, frozen)


def field_metrics(pred, truth, observed):
    anchor = observed[:, :, -1:]
    difference = pred - truth
    inc_truth = torch.cat((anchor, truth), dim=2).diff(dim=2)
    inc_pred = torch.cat((anchor, pred), dim=2).diff(dim=2)
    ny, nx = pred.shape[-2:]
    fy = torch.fft.fftfreq(ny, device=pred.device)
    fx = torch.fft.fftfreq(nx, device=pred.device)
    high = fy[:, None].square() + fx[None, :].square() >= CFG['high_spatial_frequency_cycles_per_cell'] ** 2

    def energy(value):
        spectrum = torch.fft.fft2(value, norm='ortho').abs().square()
        return (spectrum * high).mean((-2, -1))

    return {'mse': difference.square().mean((-2, -1)),
            'increment_mse': (inc_pred - inc_truth).square().mean((-2, -1)),
            'high_frequency_error': energy(difference),
            'predicted_high_frequency_energy': energy(pred),
            'target_high_frequency_energy': energy(truth),
            'predicted_increment_energy': inc_pred.square().mean((-2, -1)),
            'target_increment_energy': inc_truth.square().mean((-2, -1))}


def record(rows, cases, pred, h, y, method, seed, estimator, steps, gain):
    values = {key: value.tolist() for key, value in field_metrics(pred, y, h).items()}
    for i, case in enumerate(cases):
        for j in range(20):
            for c, name in enumerate(('u', 'v')):
                rows.append({'method': method, 'seed': seed, 'estimator': estimator,
                             'steps': steps, 'gain': gain, 'file': case['file'], 're': case['group'],
                             'start': case['start'], 'lead': j + 1, 'channel': name,
                             **{key: value[i][c][j] for key, value in values.items()}})


def batched_seconds(action, device, repeats=12):
    for _ in range(3):
        action()
    sync(device)
    timings = []
    for _ in range(repeats):
        started = time.perf_counter()
        action()
        sync(device)
        timings.append(1e3 * (time.perf_counter() - started))
    return sorted(timings)[len(timings) // 2]


def joint_cost(model, saved, h, b, noises, steps, gain, band, device, train):
    n_params = sum(p.numel() for p in model.parameters())
    macs = sum(module.weight.numel() for module in model.modules() if isinstance(module, nn.Conv2d))
    macs *= h.shape[-1] * h.shape[-2]
    backwards = sum(gain > 0 and (band is None or band[0] <= t <= band[1]) for t in times(steps)[:-1])
    cost = {'parameters': n_params, 'train_steps': saved['update'],
            'train_windows': train['cumulative_windows'], 'train_seconds_to_checkpoint': train['train_seconds'],
            'train_forward_conv_macs': macs * train['cumulative_windows'],
            'forwards_per_draw': steps, 'observation_vjps_per_draw': backwards,
            'forward_conv_macs_per_draw': steps * macs}
    for draws in (1, len(noises)):
        noise = [tuple(x[:1] for x in pack) for pack in noises[:draws]]
        cost[f'ms_{draws}_draws_excluding_backbone_and_draw_generation'] = batched_seconds(
            lambda: predict(model, saved, h[:1], b[:1], noise, steps, gain, band), device)
    return cost


def assess(out, data, device):
    frozen = json.loads((out / 'freeze.json').read_text())
    for root, key in ((out, 'files'), (HERE, 'implementation')):
        for name, checksum in frozen[key].items():
            if digest(root / name) != checksum:
                raise ValueError(f'Frozen input changed: {name}')
    prepare(data, out, device, 'assessment')
    h, b, y, cases = read_cache(out, device, 'assessment')
    noises = paths(h, CFG['assessment_sampling_seed'])
    rows, paired = [], []
    native = Native(device)
    native_macs, _ = forward_macs(native, None, h[:1], native.mean, native.std)
    costs = {'backbone': {'parameters': sum(p.numel() for p in native.parameters()),
                          'denoiser_calls': 4, 'forward_conv_linear_macs': native_macs,
                          'ms_batch1': batched_seconds(lambda: native(h[:1]), device)}}
    record(rows, cases, b, h, y, 'Backbone', '', 'point', 0, 0.)
    for seed in CFG['training_seeds']:
        simple, mean, std, checksum = load_simple(seed, device)
        with torch.no_grad():
            predictions = b + correction(simple, h, h, b, mean, std)
            latency = batched_seconds(lambda: correction(simple, h[:1], h[:1], b[:1], mean, std), device)
        _, simple_macs = forward_macs(native, simple, h[:1], mean, std)
        costs[f'SimpleRes/{seed}'] = {'parameters': sum(p.numel() for p in simple.parameters()),
                                       'forwards_per_window': 1, 'observation_vjps': 0,
                                       'forward_conv_linear_macs': simple_macs,
                                       'ms_batch1_excluding_backbone': latency, 'sha256': checksum}
        record(rows, cases, predictions, h, y, 'SimpleRes', seed, 'point', 1, 0.)
        for variant in frozen['variants']:
            lock = json.loads((out / f'{variant}-{seed}-lock.json').read_text())
            if checksum != lock['simple_sha256']:
                raise ValueError('SimpleRes weights changed after validation')
            model, saved = load_joint(out / lock['path'], device)
            train = json.loads((out / lock['path']).with_suffix('.json').read_text())
            if train['sha256'] != lock['model_sha256']:
                raise ValueError('Training receipt does not match the frozen weight')
            _, band = variant_options(variant)
            steps = lock['control']['steps']
            gain = lock['nonzero']['gain']
            outputs = {}
            for setting, strength in (('off', 0.), ('on', gain)):
                preds, recons = predict(model, saved, h, b, noises, steps, strength, band)
                outputs[setting] = {'single': (preds[0], recons[0]),
                                    'mean4': (preds.mean(0), recons.mean(0))}
                for estimator, (forecast, _) in outputs[setting].items():
                    record(rows, cases, forecast, h, y, f'{variant}/{setting}', seed, estimator, steps, strength)
                costs[f'{variant}/{seed}/{setting}'] = joint_cost(
                    model, saved, h, b, noises, steps, strength, band, device, train)
            for estimator in outputs['off']:
                off, h_off = outputs['off'][estimator]
                on, h_on = outputs['on'][estimator]
                moments = {'output_change_rms': per_case_mse(on - off).sqrt(),
                           'residual_rms_off': per_case_mse(off - b).sqrt(),
                           'history_mse_off': per_case_mse(h_off - h),
                           'history_mse_on': per_case_mse(h_on - h),
                           'forecast_mse_off': per_case_mse(off - y),
                           'forecast_mse_on': per_case_mse(on - y)}
                for i, case in enumerate(cases):
                    paired.append({'variant': variant, 'seed': seed, 'estimator': estimator,
                                   'gain': gain, 'selected_gain_including_zero': lock['selected']['gain'],
                                   'file': case['file'], 'start': case['start'],
                                   **{key: value[i].item() for key, value in moments.items()}})
    write_csv(out / 'assessment_windows.csv', rows)
    write_csv(out / 'guidance_pairs.csv', paired)
    save_json(out / 'costs.json', costs)
    print('Assessment:', len(cases), 'windows,', len(rows), 'pointwise score records.', flush=True)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('freeze', 'assess'))
    parser.add_argument('out', type=Path)
    parser.add_argument('--variants', nargs='+', choices=CFG['variants'], default=['joint'])
    parser.add_argument('--data', type=Path)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    if args.mode == 'freeze':
        freeze(args.out, args.variants)
    elif args.data is None:
        parser.error('--data is required to run assessment')
    else:
        assess(args.out, args.data, args.device)


if __name__ == '__main__':
    cli()
