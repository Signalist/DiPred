"""Audit validation, seal selections, then score held trajectories and costs."""

import argparse
import io
import os
import platform
import tarfile
import time
from pathlib import Path

import numpy as np
import torch

from reliability.backbone import configure

from ..structured_residual.core import Native, WINDOW
from .data import (CFG, HERE, PRIOR, digest, normalized, prepare, protocol_hashes, published_simple,
                   read_cache, read_json, save_json, sync)
from .diagnostics import gradient_path, interdependence, interpolator_only
from .train import field_mse, load_model, parameters, residual, schedule_for


def selection(out):
    selections = {}
    files = protocol_hashes()
    files['diagnostics.py'] = digest(HERE / 'diagnostics.py')
    validation = read_json(out / 'cache-selection.json')
    fitting = read_json(out / 'cache-fit.json')
    for seed in CFG['seed_order']:
        source = out / 'formal' / str(seed)
        receipt = read_json(source / 'fit.json')
        for name, checksum in receipt['code'].items():
            if checksum != files[name]:
                raise ValueError(f'Training implementation changed: {name}')
        for role, cache in (('fit', fitting), ('selection', validation)):
            if receipt['datasets'][role]['cache_sha256'] != cache['cache_sha256']:
                raise ValueError(f'Seed {seed} used a different {role} cache')
        stages = {}
        for name, stage in (('stage-A', 'stage_A'), ('stage-B', 'stage_B')):
            checkpoint = source / f'{name}.pt'
            checksum = receipt[stage]['checkpoint_sha256']
            if digest(checkpoint) != checksum:
                raise ValueError(f'Changed {name} checkpoint for {seed}')
            stages[name] = checksum
        chosen = {}
        for method, arm in receipt['methods'].items():
            candidates = arm['candidates']
            best = min(candidates, key=lambda row: (row['validation_mse20'], row['extra_step']))
            for candidate in candidates:
                if digest(source / f"{candidate['name']}.pt") != candidate['sha256']:
                    raise ValueError(f'Changed candidate for {seed} {method}')
            if best['name'] != arm['selected'] or best['sha256'] != arm['sha256']:
                raise ValueError(f'Violation of validation selection rule: {seed} {method}')
            if method != 'SimpleRes' and arm['fork_sha256'] != stages['stage-B']:
                raise ValueError(f'Inconsistent stage B fork: {seed} {method}')
            chosen[method] = {'sha256': best['sha256'], 'file': best['name'],
                              'mse20': best['validation_mse20']}
        selections[str(seed)] = {'fit_sha256': digest(source / 'fit.json'), 'chosen': chosen, 'stages': stages}
    return {'code': files, 'fit_cache': fitting['cache_sha256'], 'selection_cache': validation['cache_sha256'],
            'schedules': CFG['schedules'], 'primary_schedules': CFG['primary_schedules'],
            'selections': selections}


def calls(schedule, baseline=False):
    if schedule is None:
        return {'f_calls': 0, 'i_decoder_batches': 0, 'i_learned_leads': 0,
                'context_encoders': 0 if baseline else 1, 'direct_calls': 0 if baseline else 1}
    count = len(schedule)
    internal_i = max(2 * count - 3, 0)
    return {'f_calls': count, 'i_decoder_batches': internal_i + 1, 'i_learned_leads': internal_i + WINDOW - 1,
            'context_encoders': 2, 'direct_calls': 0}


def benchmark(predict, inputs, device):
    for _ in range(CFG['benchmark_warmups']):
        predict(*inputs)
    sync(device)
    samples = []
    for _ in range(CFG['benchmark_repeats']):
        started = time.perf_counter()
        predict(*inputs)
        sync(device)
        samples.append((time.perf_counter() - started) * 1000)
    count = len(inputs[0])
    return {'batch': count, 'samples_ms': samples, 'batch_median_ms': float(np.median(samples)),
            'ms_per_window': float(np.median(samples)) / count,
            'batch_p10_ms': float(np.percentile(samples, 10)), 'batch_p90_ms': float(np.percentile(samples, 90))}


@torch.no_grad()
def score_model(model, values, mean, scale, schedule, device, timed):
    def predict(history, base):
        return residual(model, (history - mean) / scale, (base - mean) / scale, schedule) * scale

    errors = []
    for h, b, truth in zip(*(value.split(12) for value in values)):
        errors.append(field_mse(b, predict(h, b), truth).cpu().numpy())
    n = CFG['benchmark_batch_size']
    timing = benchmark(predict, tuple(value[:n] for value in values[:2]), device) if timed else None
    return np.concatenate(errors), timing


def key(seed, method, schedule):
    return f'{seed}/{method}/{schedule}'


def score(out, values, cases, device, lock, validate=False):
    results = {'Native': field_mse(values[1], torch.zeros_like(values[1]), values[2]).cpu().numpy()}
    costs = {}
    diagnostics = {}
    for seed, entry in lock['selections'].items():
        origin = out / 'formal' / str(seed)
        if validate:
            model, mean, scale = load_model(origin / 'stage-A.pt', 'stage-A', device)
            diagnostics[f'{seed}/stage-A'] = {
                'curves': {'true_endpoint_oracle': interpolator_only(model, values, mean, scale)}}
            model, mean, scale = load_model(origin / 'stage-B.pt', 'stage-B', device)
            diagnostics[f'{seed}/stage-B'] = interdependence(
                model, values, cases, mean, scale, CFG['schedules']['sparse'])
        for method, member in entry['chosen'].items():
            model, mean, scale = load_model(origin / f"{member['file']}.pt", method, device)
            schedules = {'direct': None} if method == 'SimpleRes' else CFG['schedules']
            for name, schedule in schedules.items():
                label = key(seed, method, name)
                results[label], timing = score_model(model, values, mean, scale, schedule, device, not validate)
                if timing:
                    costs[label] = {'parameters': parameters(model), **calls(schedule), **timing}
            if validate and method != 'SimpleRes':
                diagnostics[f'{seed}/{method}'] = interdependence(
                    model, values, cases, mean, scale, schedule_for(method))
                if method in ('DY-path-frozen-I', 'DY-path-joint'):
                    h, b, target = normalized(tuple(x[:2] for x in values), mean, scale)
                    diagnostics[f'{seed}/{method}']['gradient'] = gradient_path(
                        model, h, b, target, frozen=method == 'DY-path-frozen-I')
        legacy, mean, scale, checksum = published_simple(seed, device)
        label = key(seed, 'SimpleRes-published', 'direct')
        results[label], timing = score_model(legacy, values, mean, scale, None, device, not validate)
        if timing:
            costs[label] = {'parameters': parameters(legacy), 'checkpoint_sha256': checksum,
                            **calls(None), **timing}
        print('scored', 'selection' if validate else 'assessment', seed, flush=True)
    return results, costs, diagnostics


def verify_published(results):
    path = PRIOR / 'raw_scores.tar.gz'
    expected = read_json(PRIOR / 'manifest.json')['archives'][path.name]['sha256']
    if digest(path) != expected:
        raise ValueError('Prior scores archive changed')
    discrepancies = {}
    with tarfile.open(path) as members:
        with np.load(io.BytesIO(members.extractfile('mse.npz').read())) as previous:
            ref = [('Native', 'Native')]
            ref.extend((key(s, 'SimpleRes-published', 'direct'), f'{s}/C0') for s in CFG['seed_order'])
            for name, original in ref:
                actual, before = results[name], previous[original]
                np.testing.assert_allclose(actual, before, rtol=2e-5, atol=1e-10, err_msg=name)
                discrepancies[name] = {'entries': actual.size, 'bitwise_equal': np.array_equal(actual, before),
                                       'max_abs_mse_delta': float(np.abs(actual - before).max())}
    return discrepancies


def validate(out, device):
    lock = selection(out)
    values, receipt = read_cache(out, 'selection', device)
    results, _, diagnostics = score(out, values, receipt['cases'], device, lock, validate=True)
    np.savez_compressed(out / 'selection-scores.npz', **results)
    save_json(out / 'validation-diagnostics.json', diagnostics)
    for seed, entry in lock['selections'].items():
        for method, item in entry['chosen'].items():
            label = key(seed, method, CFG['primary_schedules'][method])
            np.testing.assert_allclose(results[label].mean(dtype=np.float64), item['mse20'], rtol=2e-5, atol=1e-10)
    save_json(out / 'validation.json',
              {'selection': lock, 'scores_sha256': digest(out / 'selection-scores.npz'),
               'diagnostics_sha256': digest(out / 'validation-diagnostics.json')})


def freeze(out):
    lock = selection(out)
    validation = read_json(out / 'validation.json')
    if validation != {'selection': lock, 'scores_sha256': digest(out / 'selection-scores.npz'),
                      'diagnostics_sha256': digest(out / 'validation-diagnostics.json')}:
        raise ValueError('Revalidate selected models before freezing')
    lock['validation_sha256'] = digest(out / 'validation.json')
    save_json(out / 'freeze.json', lock)
    print('froze all 15 selections and predeclared schedules', digest(out / 'freeze.json'), flush=True)


def assess(out, root, device):
    lock = read_json(out / 'freeze.json')
    if lock != {**selection(out), 'validation_sha256': digest(out / 'validation.json')}:
        raise ValueError('Validation selection changed since freeze')
    prepare(out, root, 'assessment', device)
    values, receipt = read_cache(out, 'assessment', device)
    results, costs, _ = score(out, values, receipt['cases'], device, lock)
    replay = verify_published(results)
    native = Native(device=device)
    n = CFG['benchmark_batch_size']
    with torch.no_grad():
        timing = benchmark(native, (values[0][:n],), device)
    costs['Native'] = {'parameters': parameters(native), 'native_denoiser_calls': 4, **timing}
    np.savez_compressed(out / 'assessment-scores.npz', **results)
    save_json(out / 'costs.json', costs)
    save_json(out / 'assessment.json', {
        'freeze_sha256': digest(out / 'freeze.json'), 'cache_sha256': receipt['cache_sha256'],
        'scores_sha256': digest(out / 'assessment-scores.npz'), 'costs_sha256': digest(out / 'costs.json'),
        'replay_of_published_physical_mse': replay, 'environment': {
            'python': platform.python_version(), 'torch': str(torch.__version__), 'numpy': np.__version__,
            'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(device) if str(device).startswith('cuda') else None,
        },
    })
    print('checked previous published physical MSE arrays', replay, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('validate', 'freeze', 'assess'))
    parser.add_argument('out', type=Path)
    parser.add_argument('--data', type=Path, default=os.getenv('DIPRED_DATA_ROOT'))
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    configure()
    torch.use_deterministic_algorithms(True)
    if args.action == 'validate':
        validate(args.out, args.device)
    elif args.action == 'freeze':
        freeze(args.out)
    else:
        if args.data is None:
            parser.error('assessment requires --data or DIPRED_DATA_ROOT')
        assess(args.out, args.data, args.device)


if __name__ == '__main__':
    main()
