"""Generate trajectory-paired tables from completed run receipts."""

import argparse
import csv
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..core import ARMS, CONFIG, sha
from ..evaluate import csv_write

SEGMENTS = [(1, 20), (1, 200), (21, 200), (161, 200), (1, 400), (361, 400),
            (1, 600), (561, 600)]

WINDOW_METRICS = (
    'mean_error', 'fluctuation_error', 'pred_fluctuation_energy', 'fluctuation_correlation',
    'correction_energy', 'boundary_increment_error',
)

CONTRASTS = {
    'CS': ('CT', 'CS_shuffle'),
    'CM': ('CT', 'CM_shuffle'),
    'R0': ('R0_no_prev', 'CA'),
    'RS': ('R0', 'RS_shuffle', 'RS_no_prev', 'CT', 'CA'),
    'RM': ('R0', 'RM_shuffle', 'RM_no_prev', 'CT', 'CA'),
}


def read_csv(path):
    with path.open(newline='') as handle:
        return list(csv.DictReader(handle))


def grouped(rows, keys):
    result = defaultdict(list)
    for row in rows:
        result[tuple(row[k] for k in keys)].append(row)
    return result


def by_trajectory(array, cohort):
    file_index = defaultdict(list)
    for row, record in enumerate(cohort):
        file_index[record['file']].append(row)
    return {file: array[indices].mean(axis=0, dtype=np.float64) for file, indices in file_index.items()}


def load_common(path, cohort, partial):
    with np.load(path) as raw:
        values = raw['mse']
        if (not partial and values.shape != (len(cohort), CONFIG['horizon'], 2)) or not np.isfinite(values).all():
            raise ValueError(f'Invalid common-history array in {path}')
        return by_trajectory(values, cohort)


def paired_window_mechanisms(scores, cases, names, index, destination):
    rows = []
    for arm in ('Native', *names):
        if arm == 'C0':
            continue
        for target, (first, last), metric in itertools.product(('C0', *CONTRASTS.get(arm, ())), SEGMENTS, WINDOW_METRICS):
            start = (first - 1) // 20 + int(metric == 'boundary_increment_error' and first == 1)
            stop = last // 20
            if start == stop:
                continue
            paired = []
            for seed in CONFIG['seeds']:
                candidate_seed = 'Native' if arm == 'Native' else seed
                a = scores.get((candidate_seed, arm), {}).get(metric)
                b = scores.get((seed, target), {}).get(metric)
                if a and b and min(len(a[cases[0]]), len(b[cases[0]])) >= stop:
                    paired.append((seed, np.stack([a[c][start:stop].mean() for c in cases]),
                                   np.stack([b[c][start:stop].mean() for c in cases])))
            if not paired:
                continue
            values = np.stack([np.stack((a, b)) for _, a, b in paired])
            paired.append(('seed_mean', *values.mean(0)))
            for seed, a, b in paired:
                difference = a - b
                lower, upper = np.quantile(difference[index].mean(1), (0.025, 0.975))
                rows.append({
                    'seed': seed, 'method': arm, 'reference': target, 'segment': f'{first}-{last}',
                    'metric': metric, 'method_mean': a.mean(), 'reference_mean': b.mean(),
                    'method_minus_reference': difference.mean(), 'low95': lower, 'high95': upper,
                    'trajectories': len(cases), 'training_seeds': len(values) if seed == 'seed_mean' else 1,
                })
    if rows:
        csv_write(destination / 'paired_window_mechanisms.csv', rows)


def run_outputs(root, destination, partial):
    native = root / 'native'
    cohort = read_csv(native / 'cohort.csv')
    files = {r['file']: r for r in cohort}
    arms = {}
    scores = {}
    for seed in CONFIG['seeds']:
        seed_root = root / 'formal' / str(seed)
        controls = (root / 'amplitude_control' / str(seed)).glob('*/training.json')
        for receipt_file in sorted([*seed_root.glob('*/training.json'), *controls]):
            receipt = json.loads(receipt_file.read_text())
            arm = receipt['arm']
            folder = receipt_file.parent
            if sha(folder / 'model.pt') != receipt['weight_sha256']:
                raise ValueError(f'Mismatched weights in {folder}')
            if read_csv(folder / 'cohort.csv') != cohort:
                raise ValueError(f'Mismatched evaluation cohort in {folder}')
            arms[seed, arm] = folder, receipt
    names = (*ARMS, 'CA') if (root / 'amplitude_control').exists() else tuple(ARMS)
    expected = {(seed, arm) for seed in CONFIG['seeds'] for arm in names}
    missing = expected - set(arms)
    if missing and not partial:
        raise ValueError(f'Missing trained/signed outputs: {sorted(missing)}')

    folders = {('Native', 'Native'): native, **{key: val[0] for key, val in arms.items()}}
    for key, path in folders.items():
        with np.load(path / 'closed_loop.npz') as raw:
            measure = raw['mse']
            if measure.shape != (len(cohort), CONFIG['horizon'], 2) and not partial:
                raise ValueError(f'Wrong forecast length in {path}')
            if not all(np.isfinite(raw[name]).all() for name in raw.files):
                raise ValueError(f'Invalid forecast measures in {path}')
            if not np.allclose(measure.reshape(len(cohort), -1, 20, 2).mean(2),
                               raw['mean_error'] + raw['fluctuation_error'], rtol=1e-5, atol=1e-9):
                raise ValueError(f'Error decomposition inconsistent in {path}')
            scores[key] = {k: by_trajectory(raw[k], cohort) for k in raw.files}

    for key, (path, _) in arms.items():
        common = path / 'common_history.npz'
        if not common.exists():
            if partial:
                continue
            raise ValueError(f'Missing common-history evaluation in {path}')
        scores[key]['common_mse'] = load_common(common, cohort, partial)
        if key[1] == 'C0':
            c0 = scores[key]
            if not all(np.array_equal(c0['mse'][f], c0['common_mse'][f]) for f in files):
                raise ValueError('C0 anchor and its common-history forecast disagree')
        if key[1] == 'C0':
            native_on_c0 = path.parent / 'native_on_C0.npz'
            if native_on_c0.exists():
                scores[key[0], 'Native'] = {'common_mse': load_common(native_on_c0, cohort, partial)}
            elif not partial:
                raise ValueError(f'Missing frozen-backbone common-history evaluation in {native_on_c0}')

    seed_segments, per_case, leads, diagnostics = [], [], [], []
    frame_metrics = ['mse', 'checkpoint_normalized_mse', 'common_mse', 'correction_energy_by_frame']
    for (seed, arm), values in scores.items():
        for metric in frame_metrics:
            if metric not in values:
                continue
            tensor = np.stack(list(values[metric].values()))
            for lead, x in enumerate(tensor.mean(0), 1):
                leads.append({'seed': seed, 'arm': arm, 'metric': metric, 'lead': lead,
                              'u': x[0], 'v': x[1], 'joint': x.mean()})
        for a, b in SEGMENTS:
            row = {'seed': seed, 'arm': arm, 'segment': f'{a}-{b}'}
            for f in files:
                case = {**row, 'file': f, 're': float(files[f]['re']), 'aoa': float(files[f]['aoa'])}
                for name in ('mse', 'checkpoint_normalized_mse', 'common_mse'):
                    vals = values[name][f][a-1:b].mean(0) if name in values and b <= len(values[name][f]) else [np.nan, np.nan]
                    case[f'{name}_u'], case[f'{name}_v'] = vals
                    case[name] = np.mean(vals)
                per_case.append(case)
            keys = [key for key in case if key not in row and key not in ('file', 're', 'aoa')]
            for key in keys:
                vals = [x[key] for x in per_case[-len(files):]]
                row[key] = np.mean(vals)
            seed_segments.append(row)
            for metric, vals in values.items():
                if metric in frame_metrics or not vals:
                    continue
                window_metric = not metric.startswith(('true_residual_', 'correction_raw_', 'correction_demeaned_'))
                start, stop = ((a-1) // 20, b // 20) if window_metric else (a-1, b)
                start += metric == 'boundary_increment_error' and a == 1
                total = np.stack(list(vals.values()))
                if total.shape[1] < stop or start == stop:
                    continue
                result = total[:, start:stop].mean((0, 1))
                diagnostics.append({**{k: row[k] for k in ('seed', 'arm', 'segment')}, 'metric': metric,
                                    'joint': np.mean(result), 'u': result[0] if window_metric else '',
                                    'v': result[1] if window_metric else ''})

    csv_write(destination / 'per_seed_segment.csv', seed_segments)
    csv_write(destination / 'lead_curves.csv', leads)
    csv_write(destination / 'mechanism_metrics.csv', diagnostics)
    csv_write(destination / 'per_trajectory.csv', per_case)
    condition = []
    for variables in (('re',), ('aoa',), ('re', 'aoa')):
        keys = ('seed', 'arm', 'segment', *variables)
        for (seed, arm, segment, *values), rows in grouped(per_case, keys).items():
            labels = dict(zip(variables, values))
            condition.append({'seed': seed, 'arm': arm, 'segment': segment, 'condition': '+'.join(variables),
                              'value': ','.join(map(str, values)),
                              're': labels.get('re', ''), 'aoa': labels.get('aoa', ''),
                              'trajectories': len(rows), **{
                                  key: np.mean([r[key] for r in rows])
                                  for key in rows[0] if key.startswith(('mse', 'checkpoint_normalized_mse', 'common_mse'))
                              }})
    csv_write(destination / 'per_condition.csv', condition)

    working = {
        (row['seed'], row['arm'], row['segment'], row['file']): row for row in per_case
    }
    comparisons = []
    cases = sorted(files)
    index = np.random.default_rng(92855).integers(len(cases), size=(CONFIG['bootstrap_repetitions'], len(cases)))
    for arm in ('Native', *names):
        if arm == 'C0':
            continue
        for reference, segment, metric in itertools.product(('C0', *CONTRASTS.get(arm, ())),
                                                             [f'{a}-{b}' for a, b in SEGMENTS], ('mse', 'common_mse')):
            pairs = []
            for seed in CONFIG['seeds']:
                candidate_seed = 'Native' if arm == 'Native' and metric == 'mse' else seed
                try:
                    a = np.array([working[candidate_seed, arm, segment, f][metric] for f in cases])
                    b = np.array([working[seed, reference, segment, f][metric] for f in cases])
                except KeyError:
                    continue
                if np.isfinite(a).all() and np.isfinite(b).all():
                    pairs.append((seed, a, b))
            if not pairs:
                continue
            combined = np.stack([np.stack((a, b)) for _, a, b in pairs]).mean(0)
            pairs.append(('seed_mean', *combined))
            for seed, a, b in pairs:
                if not (b > 0).all():
                    raise ValueError(f'Zero denominator in {seed} {reference} {segment}')
                bootstrap = 100 * (1 - a[index].mean(1) / b[index].mean(1))
                low, high = np.quantile(bootstrap, (0.025, 0.975))
                comparisons.append({
                    'seed': seed, 'method': arm, 'reference': reference, 'segment': segment,
                    'metric': metric, 'method_mean': a.mean(), 'reference_mean': b.mean(),
                    'improvement_pct': 100 * (1 - a.mean()/b.mean()), 'low95_pct': low, 'high95_pct': high,
                    'improved': int((a < b).sum()), 'degraded': int((a > b).sum()), 'trajectories': len(cases),
                })
    if comparisons:
        csv_write(destination / 'paired_comparisons.csv', comparisons)
    paired_window_mechanisms(scores, cases, names, index, destination)

    costs = [{'seed': 'Native', 'arm': 'Native', 'parameters': 0, 'training_s': 0,
              'training_peak_bytes': 0, 'train_steps': 0, 'cache_native_calls': 0,
              **json.loads((native / 'timing.json').read_text())}]
    for (seed, arm), (_, receipt) in sorted(arms.items()):
        costs.append({
            'seed': seed, 'arm': arm, 'parameters': receipt['parameters'],
            'training_s': receipt['seconds'] + receipt['warmup']['seconds'],
            'training_peak_bytes': max(receipt['peak_cuda_bytes'], receipt['warmup']['peak_cuda_bytes']),
            'train_steps': CONFIG['warmup_steps'] + sum(stage['steps'] for stage in receipt['stages']),
            'cache_native_calls': sum(stage['native_calls'] for stage in receipt['stages']), **receipt['timing'],
        })
    csv_write(destination / 'costs.csv', costs)
    return folders, missing


def geometry(folders, dest):
    all_rows, summary = [], []
    for (seed, arm), path in folders.items():
        file = path / 'true_residual_diagnostics.csv'
        if file.exists():
            for row in read_csv(file):
                all_rows.append({**row, 'seed': seed, 'arm': arm})
    if not all_rows:
        return
    csv_write(dest / 'residual_geometry_by_origin.csv', all_rows)
    keys = ('arm', 'centered', 'patch', 'stride', 'rank', 'pairing')
    for group, rows in grouped(all_rows, keys).items():
        by_file = grouped(rows, ('file',))
        for kind in ('subspace', 'mode'):
            frame_keys = ('energy', 'effective_rank', 'participation', 'cutoff_gap', 'internal_gap', 'rms')
            frame_stats = {k: np.mean([np.mean([float(x[k]) for x in y]) for y in by_file.values()]) for k in frame_keys}
            valid_by_file = [
                np.sum([int(r[kind + '_valid']) for r in x]) / np.sum([int(r['pairs']) for r in x])
                for x in by_file.values()
            ]
            by_file_valid = []
            for entries in by_file.values():
                weight = np.array([int(x[kind + '_valid']) for x in entries])
                vals = np.array([float(x[kind]) for x in entries])
                active = weight > 0
                if active.any():
                    by_file_valid.append(np.average(vals[active], weights=weight[active]))
            summary.append({**dict(zip(keys, group)), 'kind': kind, 'valid_coverage': np.mean(valid_by_file),
                            'similarity': np.mean(by_file_valid) if by_file_valid else np.nan,
                            'trajectories_with_valid_pairs': len(by_file_valid), **frame_stats})
    csv_write(dest / 'residual_geometry_summary.csv', summary)
    paired = []
    comparisons = ['within_window_lag_10', 'lag_40', 'shuffled_same_trajectory_origin',
                   'shuffled_same_condition_other_origin', 'shuffled_same_Re_other_angle']
    for group, rows in grouped(all_rows, ('arm', 'centered', 'patch', 'stride', 'rank')).items():
        for label in comparisons:
            for kind in ('subspace', 'mode'):
                differences_by_file = defaultdict(list)
                for origin, entries in grouped(rows, ('seed', 'file', 'start')).items():
                    measures = {row['pairing']: float(row[kind]) for row in entries}
                    if 'within_window_lag_1' in measures and label in measures:
                        difference = measures['within_window_lag_1'] - measures[label]
                        if np.isfinite(difference):
                            differences_by_file[origin[1]].append(difference)
                if not differences_by_file:
                    continue
                differences = np.array([np.mean(x) for x in differences_by_file.values()])
                rng = np.random.default_rng(92855)
                resampled = rng.choice(differences, (CONFIG['bootstrap_repetitions'], len(differences))).mean(1)
                lower, upper = np.quantile(resampled, (0.025, 0.975))
                paired.append({
                    **dict(zip(keys[:-1], group)), 'kind': kind, 'reference': label,
                    'adjacency_excess': differences.mean(), 'low95': lower, 'high95': upper,
                    'trajectories': len(differences),
                })
    if paired:
        csv_write(dest / 'residual_geometry_paired.csv', paired)


def gradient_examples(cache_rows, updates):
    batch = CONFIG['train_batch']
    epoch, remainder = divmod(updates, (cache_rows + batch - 1) // batch)
    return epoch * cache_rows + remainder * batch


def export_training(run, destination):
    rows = []
    for suite in ('tuning', 'formal', 'amplitude_control'):
        for path in sorted((run / suite).glob('*/*/training.json')):
            record = json.loads(path.read_text())
            for i, stage in enumerate(record['stages'], 1):
                cal = stage['calibration']
                starting_ratio, cal_coverage = '', ''
                if cal:
                    gradients = np.asarray(cal['batch_grad_norms_data_structure'])
                    starting_ratio = record['lambda'] * gradients[:, 1].mean() / gradients[:, 0].mean()
                    cal_coverage = np.mean(cal['batch_valid'])
                    if not np.isclose(starting_ratio, record['requested_gradient_ratio'], rtol=1e-5):
                        raise ValueError(f'Gradient calibration disagrees with the training receipt: {path}')
                blocks = stage['training']['100_step_blocks']
                spectrum = stage['training']['last_batch_spectrum']
                rows.append({
                    'suite': suite, 'seed': record['seed'], 'arm': record['arm'], 'stage': i,
                    'windows': stage['depth'], 'updates': stage['steps'], 'distinct_cache_rows': stage['cache_rows'],
                    'optimizer_sample_windows': gradient_examples(stage['cache_rows'], stage['steps']),
                    'requested_ratio': record['requested_gradient_ratio'], 'lambda': record['lambda'],
                    'measured_ratio_at_calibration': starting_ratio, 'pair_coverage_at_calibration': cal_coverage,
                    'first_block_data_loss': blocks[0]['data'], 'last_block_data_loss': blocks[-1]['data'],
                    'last_block_correction_energy': blocks[-1]['correction_mse'],
                    'last_block_gradient_norm': blocks[-1]['gradient_norm'],
                    'last_block_pair_coverage': blocks[-1]['coverage'] if record['lambda'] else '',
                    'last_batch_effective_rank': spectrum['effective_rank'],
                    'last_batch_cutoff_gap': spectrum['cutoff_gap'],
                    'last_batch_internal_gap': spectrum['internal_gap'],
                    'last_batch_subspace_frame_coverage': spectrum['sub_ok'],
                    'last_batch_mode_frame_coverage': spectrum['mode_ok'],
                    'development_mse200': stage['development_mse200'],
                    'cache_native_calls': stage['native_calls'],
                    'cache_seconds': stage['cache_seconds'], 'optimization_seconds': stage['optimization_seconds'],
                })
    if rows:
        csv_write(destination / 'training_evidence.csv', rows)


def export_correction_geometry(folders, destination):
    groups = defaultdict(list)
    for (seed, arm), path in folders.items():
        source = path / 'correction_diagnostics.csv'
        if source.is_file():
            for row in read_csv(source):
                groups[arm, row['centered'], row['pairing'], seed].append(row)
    output = []
    for (arm, centered, pairing, seed), rows in sorted(groups.items()):
        files = grouped(rows, ('file',))
        for kind in ('subspace', 'mode'):
            values, coverages = [], []
            for instances in files.values():
                valid = np.array([int(x[f'{kind}_valid']) for x in instances])
                similarity = np.array([float(x[kind]) for x in instances])
                active = valid > 0
                if active.any():
                    values.append(np.average(similarity[active], weights=valid[active]))
                coverages.append(valid.sum() / sum(int(x['pairs']) for x in instances))
            output.append({
                'arm': arm, 'seed': seed, 'centered': centered, 'pairing': pairing, 'kind': kind,
                'similarity': np.mean(values) if values else np.nan,
                'valid_pair_coverage': np.mean(coverages),
                'trajectories_with_valid_pairs': len(values), 'trajectories': len(files),
            })
    if output:
        csv_write(destination / 'correction_geometry_summary.csv', output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--partial', action='store_true')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    files, missing = run_outputs(args.run, args.out, args.partial)
    geometry(files, args.out)
    export_correction_geometry(files, args.out)
    export_training(args.run, args.out)
    manifest = {
        'run': str(args.run.resolve()),
        'missing_formal_arms': sorted(missing),
        'files': {
            str(p.relative_to(args.run)): sha(p) for p in sorted(args.run.rglob('*'))
            if p.is_file() and p.name != 'run.log'
        },
    }
    (args.out / 'artifact_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    main()
