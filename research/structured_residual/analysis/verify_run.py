"""Require all registered benchmark arms and match their receipts to artifacts."""

import argparse
import json
from pathlib import Path

import numpy as np

from ..core import ARMS, CHECKPOINT, CONFIG, HERE, ROOT, SOURCE_PROTOCOL, sha
from ..run import TUNING_ARMS, candidate_path
from .report import read_csv, run_outputs


def read(path):
    return json.loads(path.read_text())


def verify(root, out):
    provenance = read(root / 'provenance.json')
    if provenance['smoke'] or provenance['config'] != CONFIG:
        raise ValueError('Expected the full registered configuration')
    for name, digest in provenance['study_sources'].items():
        if sha(HERE / name) != digest:
            raise ValueError(f'Executed source no longer matches: {name}')
    if sha(HERE / 'protocol.json') != provenance['config_sha256']:
        raise ValueError('Configuration digest disagrees')
    if provenance['checkpoint_sha256'] != '834260c9838b058d3e415b1efbd3fa19f7998884a36e46d14d62b10ed3ad8cfe':
        raise ValueError('The native checkpoint differs from the registered one')
    if sha(CHECKPOINT) != provenance['checkpoint_sha256'] or sha(SOURCE_PROTOCOL) != provenance['source_protocol_sha256']:
        raise ValueError('Frozen checkpoint or upstream data inventory differs from the executed run')
    for path, digest in provenance['native_code_sha256'].items():
        if sha(ROOT / path) != digest:
            raise ValueError(f'Frozen sampler source differs from the executed run: {path}')
    cohort = read_csv(root / 'native' / 'cohort.csv')
    expected_cohort = {(r['file'], start, float(r['re']), float(r['aoa']))
                       for r in provenance['development'] for start in CONFIG['development_starts']}
    observed_cohort = {(r['file'], int(r['start']), float(r['re']), float(r['aoa'])) for r in cohort}
    if expected_cohort != observed_cohort or len(cohort) != len(expected_cohort):
        raise ValueError('Evaluation cohort differs from the registered trajectories and starting frames')
    if {r['group'] for r in provenance['train']} & {r['group'] for r in provenance['development']}:
        raise ValueError('Training and development conditions overlap')
    expected_count = 1 + len(ARMS) * len(CONFIG['seeds'])
    if len(list((root / 'formal').glob('*/*/training.json'))) + 1 != expected_count:
        raise ValueError('Unexpected number of formal model receipts')

    selection = read(root / 'development_selection.json')
    tuning = root / 'tuning'
    tune_seed = CONFIG['tuning_seed']
    tune_weights = {}
    for baseline, methods in TUNING_ARMS.items():
        for arm in methods:
            table = selection[arm]['candidates']
            if [r['ratio'] for r in table] != CONFIG['regularizer_gradient_ratios']:
                raise ValueError(f'Missing registered tuning attempts for {arm}')
            for trial in table:
                ratio = trial['ratio']
                path = candidate_path(tuning, arm if ratio else baseline, tune_seed, ratio)
                if root / trial['weights'] != path:
                    raise ValueError(f'Unexpected tuning weight path: {trial["weights"]}')
                record = read(path / 'training.json')
                if (sha(path / 'model.pt') != record['weight_sha256']
                    or record['stages'][-1]['development_mse200'] != trial['mse200']):
                    raise ValueError(f'Inconsistent tuning result: {path}')
                tune_weights[str(path.relative_to(root) / 'model.pt')] = record['weight_sha256']
            winner = min(table, key=lambda row: row['mse200'])
            positive = min(table[1:], key=lambda row: row['mse200'])
            if (winner['ratio'], positive['ratio']) != (selection[arm]['winner_including_zero'],
                                                         selection[arm]['positive_for_mechanism']):
                raise ValueError(f'Selection did not follow 200-frame MSE: {arm}')

    checked = {}
    cohorts = {}
    out.mkdir(parents=True, exist_ok=True)
    run_outputs(root, out, partial=False)
    for seed in CONFIG['seeds']:
        warm_hashes = {}
        for arm, (family, kind, _) in ARMS.items():
            ratio = selection[arm.split('_')[0]]['positive_for_mechanism'] if kind else 0.
            path = candidate_path(root / 'formal', arm, seed, ratio)
            record = read(path / 'training.json')
            timing = record['timing']
            if timing['sampler_calls'] != timing['windows'] or timing['denoiser_calls'] != 4 * timing['windows']:
                raise ValueError(f'Backbone call budget mismatch: {path}')
            if [(s['depth'], s['steps']) for s in record['stages']] != [tuple(s) for s in CONFIG['stages']]:
                raise ValueError(f'Closed-loop training budget mismatch: {path}')
            warm = sha(root / 'warmup' / str(seed) / f'{family}.pt')
            if record['warmup_sha256'] != warm:
                raise ValueError(f'Warmup weight provenance mismatch: {path}')
            if warm_hashes.setdefault(family, warm) != warm:
                raise ValueError(f'Warmup mismatch within {family} seed {seed}')
            counts = [s['cache_rows'] for s in record['stages']]
            if cohorts.setdefault(seed, counts) != counts:
                raise ValueError(f'Training cache cohort mismatch: {path}')
            scores = np.load(path / 'closed_loop.npz')
            if not np.isclose(scores['mse'][:, :200].mean(), record['stages'][-1]['development_mse200'], rtol=1e-6):
                raise ValueError(f'Final stage resource receipt disagrees with saved curve: {path}')
            if (arm == 'C0') != (path / 'true_residual_diagnostics.csv').is_file():
                raise ValueError(f'Unexpected residual-geometry diagnostics: {path}')
            if len(read_csv(path / 'lead.csv')) != CONFIG['horizon']:
                raise ValueError(f'Lead export is incomplete: {path}')
            checked[str(path.relative_to(root) / 'model.pt')] = record['weight_sha256']
    failures = [str(f.relative_to(root)) for f in root.rglob('failures.log') if f.stat().st_size]
    result = {
        'status': 'verified_full_development_suite',
        'config_sha256': provenance['config_sha256'],
        'training_commit': provenance['run_git_head'],
        'native_checkpoint_sha256': provenance['checkpoint_sha256'],
        'formal_arms': len(checked),
        'tuning_models': len(tune_weights),
        'training_seeds': CONFIG['seeds'],
        'cache_rows_by_seed': cohorts,
        'development_horizon': CONFIG['horizon'],
        'retained_failed_attempts': failures,
        'weights': checked,
        'tune_weights': tune_weights,
    }
    (out / 'verification.json').write_text(json.dumps(result, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    verify(args.run, args.out)


if __name__ == '__main__':
    main()
