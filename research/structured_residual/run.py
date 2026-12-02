import argparse
import json
import os
import traceback
from pathlib import Path

import torch

from .core import ARMS, CONFIG, HERE, Native, WINDOW, Corrector, sha
from .data import load_cases, normalization, policy_cache
from .evaluate import evaluate, quick_score, shared_cases, shared_score, timing
from .train import train_arm, warmup

TUNING_ARMS = {'C0': ('CT', 'CS', 'CM'), 'R0': ('RS', 'RM')}


def save_json(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def read_model(directory, device):
    state = torch.load(directory / 'model.pt', map_location=device)
    model = Corrector(state['family']).to(device)
    model.load_state_dict(state['model'])
    return model.eval()


def candidate_path(out, arm, seed, ratio):
    return out / str(seed) / f'{arm}-{ratio:g}'


def run(args):
    device = 'cuda'
    smoke = args.mode == 'smoke'
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    native = Native(device)
    train, train_receipt = load_cases(args.data, 'train', device, smoke)
    dev, dev_receipt = load_cases(args.data, 'development', device, smoke)
    mean, scale = normalization(train)
    provenance = {
        **native.provenance(), 'study_sources': {p.name: sha(p) for p in sorted(HERE.glob('*.py'))},
        'config_sha256': sha(HERE / 'protocol.json'), 'config': CONFIG, 'smoke': smoke,
        'training_normalization': {'mean': mean.flatten().tolist(), 'std': scale.flatten().tolist(),
                                   'uniform_cell_weights': True},
        'train': train_receipt, 'development': dev_receipt,
        'cases': {'train': len(train), 'development': len(dev)},
    }
    receipt_path = out / 'provenance.json'
    if receipt_path.exists():
        existing = json.loads(receipt_path.read_text())
        if {k: v for k, v in provenance.items() if k != 'run_git_head'} != {
            k: v for k, v in existing.items() if k != 'run_git_head'
        }:
            raise RuntimeError('Run inputs have changed. Use a separate output directory.')
    else:
        save_json(receipt_path, provenance)

    native_path = out / 'native'
    native_path.mkdir(exist_ok=True)
    initial = dev[0][1][None, :, :WINDOW]
    if not (native_path / 'closed_loop.npz').exists():
        evaluate(native, None, dev, mean, scale, native_path, truth_geometry=True, smoke=smoke)
    if not (native_path / 'timing.json').exists():
        save_json(native_path / 'timing.json', timing(native, None, initial, mean, scale))
    if args.mode == 'native':
        return

    warmup_cache = None

    def attempt(arm, seed, ratio, parent, geometry=False):
        nonlocal warmup_cache
        path = candidate_path(parent, arm, seed, ratio)
        receipt = path / 'training.json'
        if receipt.exists():
            data = json.loads(receipt.read_text())
            if sha(path / 'model.pt') != data['weight_sha256']:
                raise RuntimeError(f'Weight checksum mismatch in {path}')
            return data
        warm_dir = out / 'warmup' / str(seed)
        warm_dir.mkdir(parents=True, exist_ok=True)
        path.mkdir(parents=True, exist_ok=True)
        family = ARMS[arm][0]
        warm_path = warm_dir / f'{family}.pt'
        if not warm_path.exists():
            if warmup_cache is None:
                warmup_cache = policy_cache(native, None, train, 1, mean, scale)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            from time import monotonic
            tick = monotonic()
            state = warmup(native, family, seed, warmup_cache, mean, scale, 12 if smoke else CONFIG['warmup_steps'])
            state['log']['seconds'] = monotonic() - tick
            state['log']['peak_cuda_bytes'] = torch.cuda.max_memory_allocated()
            torch.save(state, warm_path)
        try:
            model, record = train_arm(native, arm, seed, ratio, train, mean, scale, warm_path, path,
                                      lambda m: quick_score(native, m, dev, mean, scale), smoke)
            evaluate(native, model, dev, mean, scale, path, truth_geometry=geometry, smoke=smoke)
            record['timing'] = timing(native, model, initial, mean, scale)
            save_json(receipt, record)
        except Exception:
            with (path / 'failures.log').open('a') as failure:
                traceback.print_exc(file=failure)
            raise
        return record

    if smoke:
        for arm, (_, kind, _) in ARMS.items():
            attempt(arm, CONFIG['seeds'][0], 0.03 if kind else 0., out / 'formal', geometry=arm == 'C0')
    else:
        selection_path = out / 'development_selection.json'
        if args.mode in ('full', 'tune'):
            seed = CONFIG['tuning_seed']
            decisions = {}
            for baseline, methods in TUNING_ARMS.items():
                reference = attempt(baseline, seed, 0., out / 'tuning')
                for arm in methods:
                    records = [reference] + [
                        attempt(arm, seed, ratio, out / 'tuning')
                        for ratio in CONFIG['regularizer_gradient_ratios'] if ratio
                    ]
                    table = [
                        {'ratio': r['requested_gradient_ratio'], 'mse200': r['stages'][-1]['development_mse200'],
                         'lambda': r['lambda'], 'weights': str(candidate_path(out / 'tuning', r['arm'], seed, r['requested_gradient_ratio']).relative_to(out))}
                        for r in records
                    ]
                    best = min(table, key=lambda x: x['mse200'])
                    positive = min(table[1:], key=lambda x: x['mse200'])
                    decisions[arm] = {'candidates': table, 'winner_including_zero': best['ratio'],
                                      'positive_for_mechanism': positive['ratio']}
                    print(f'{arm} selection {decisions[arm]}', flush=True)
            save_json(selection_path, decisions)
        if args.mode == 'tune':
            return
        decisions = json.loads(selection_path.read_text())
        seeds = args.seeds or CONFIG['seeds']
        for seed in seeds:
            for arm, (_, kind, _) in ARMS.items():
                parent = arm.split('_')[0]
                ratio = decisions[parent]['positive_for_mechanism'] if kind else 0.
                attempt(arm, seed, ratio, out / 'formal', geometry=arm == 'C0')

    for seed in ([CONFIG['seeds'][0]] if smoke else seeds):
        formal = out / 'formal' / str(seed)
        trained = sorted(p for p in formal.iterdir() if p.is_dir())
        if all((p / 'common_history.npz').exists() for p in trained) and (formal / 'native_on_C0.npz').exists():
            continue
        anchor = read_model(candidate_path(out / 'formal', 'C0', seed, 0.), device)
        fixed = shared_cases(native, anchor, dev, mean, scale)
        shared_score(None, fixed, dev, mean, scale, formal)
        (formal / 'common_history.npz').replace(formal / 'native_on_C0.npz')
        for path in trained:
            model = read_model(path, device)
            shared_score(model, fixed, dev, mean, scale, path)
        del fixed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('native', 'smoke', 'tune', 'formal', 'full'))
    parser.add_argument('--data', default=os.environ.get('DIPRED_DATA_ROOT'), required='DIPRED_DATA_ROOT' not in os.environ)
    parser.add_argument('--out', required=True)
    parser.add_argument('--seeds', type=int, nargs='+')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
