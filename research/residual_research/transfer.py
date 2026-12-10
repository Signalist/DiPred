"""Apply the same descriptive diagnostics to other measured or numerical domains."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from research.residual_20to20.data import digest, predict_native
from research.structured_residual.core import Native
from .structure import analyze


def cylinder(native, manifest, data):
    cases, fields, receipts = [], [], []
    for row in json.loads(manifest.read_text()):
        path = data / row['domain'] / row['kind'] / (Path(row['file']).stem + '.npy')
        sha256 = digest(path)
        if sha256 != row['sha256']:
            raise ValueError(f'Cylinder source differs from the manifest: {path}')
        field = np.load(path, mmap_mode='r')
        for start in (0, 2770):
            part = field[:, start:start+40].copy()
            if part.shape != (2, 40, 32, 64) or not np.isfinite(part).all():
                raise ValueError(f'Bad cylinder field: {path}')
            fields.append(part)
            cases.append(dict(file=row['file'], start=start, group=row['re'], aoa=np.nan))
        receipts.append({'file': row['file'], 'sha256': sha256, 'dt': row['dt']})
    history, target = torch.tensor(np.stack(fields), device=native.mean.device).split(20, dim=2)
    prediction = predict_native(native, history)
    return (target - prediction).cpu().numpy().transpose(0, 2, 1, 3, 4),         target.cpu().numpy().transpose(0, 2, 1, 3, 4), cases, receipts


def periodic_ns(forecast_path, source_path):
    packed = torch.load(forecast_path, map_location='cpu')
    raw = torch.load(source_path, map_location='cpu')
    history = packed['history'] * packed['std'] + packed['mean']
    target = packed['target'] * packed['std'] + packed['mean']
    torch.testing.assert_close(history, raw['fields'][:, :, :20], atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(target, raw['fields'][:, :, 20:], atol=2e-6, rtol=1e-5)
    forecast = packed['predictions']['regression']['base'] * packed['std'] + packed['mean']
    cases = [dict(file=str(seed), start=0, group=nu, aoa=np.nan) for seed, nu in zip(raw['seeds'], raw['nu'])]
    return ((target-forecast).numpy().transpose(0, 2, 1, 3, 4), target.numpy().transpose(0, 2, 1, 3, 4),
            cases, {'forecast_sha256': digest(forecast_path), 'source_sha256': digest(source_path)})


def burgers(path, dataset, predictor):
    record = torch.load(path, map_location='cpu')
    if record['split'] != 'development_validation':
        raise ValueError('Burgers cache role changed')
    blocks = sorted(dataset.glob('development_validation_*.npy'))
    if not blocks:
        raise ValueError('Missing Burgers source blocks')
    raw = []
    for block in blocks:
        ledger = json.loads(block.with_suffix('.json').read_text())
        if digest(block) != ledger['retained_sha256']:
            raise ValueError(f'Changed Burgers source: {block}')
        raw.append(np.load(block))
    raw = torch.from_numpy(np.concatenate(raw))
    ids, starts = record['trajectory_index'], record['window_start']
    frame = starts[:, None] + torch.arange(20)
    for name, offset in [('history', 0), ('target', 20)]:
        unscaled = record[name] * record['std'] + record['mean']
        torch.testing.assert_close(unscaled, raw[ids[:, None], frame + offset], atol=2e-6, rtol=1e-5)
    if digest(predictor / 'regression.pt') != record['checkpoint_sha256']:
        raise ValueError('Burgers checkpoint SHA mismatch')
    archived = torch.load(predictor / 'regression_development_forecasts.pt', map_location='cpu')
    torch.testing.assert_close(record['prediction'] * record['std'] + record['mean'],
                               archived[starts // 20, ids], atol=2e-6, rtol=1e-5)
    residual = ((record['target'] - record['prediction']) * record['std']).numpy()
    a, b = residual[:, :-1], residual[:, 1:]
    similarity = np.abs((a * b).sum(-1) / np.maximum(np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), 1e-30))
    # A scalar 1-D snapshot is a vector. E1 is tautological; report the angle.
    return pd.DataFrame({
        'trajectory': np.repeat(record['trajectory_index'].numpy(), residual.shape[1]),
        'window_start': np.repeat(record['window_start'].numpy(), residual.shape[1]),
        'lead': np.tile(np.arange(1, residual.shape[1]+1), len(residual)),
        'mse': (residual**2).mean(-1).ravel(),
        'adjacent_vector_angle': np.pad(np.degrees(np.arccos(similarity.clip(0, 1))),
                                       ((0, 0), (0, 1)), constant_values=np.nan).ravel(),
    }), {'forecast_sha256': digest(path), 'checkpoint_sha256': record['checkpoint_sha256'],
         'dataset_protocol_sha256': digest(dataset / 'subset_protocol.json')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runtime', type=Path)
    parser.add_argument('cylinder_cache', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    out = args.output
    protocol = Path('Corrector-no-gt/complement/results/data_forced_test.json')
    ns_path = args.runtime / 'runs/ns_feedback_transfer/validation_predictions.pt'
    raw_ns = args.runtime / 'datasets/ns_periodic_v1/validation.pt'
    burgers_path = args.runtime / 'runs/pdebench_burgers_issued_cache_v2/regression_development_validation.pt'
    record = {'cylinder_manifest_sha256': digest(protocol)}
    analyses = [
        ('controlled_cylinder', cylinder(Native(), protocol, args.cylinder_cache)),
        ('periodic_ns', periodic_ns(ns_path, raw_ns)),
    ]
    collected = [[], [], []]
    for role, (r, truth, cases, receipt) in analyses:
        record[role] = receipt
        spectra, edges, local, _ = analyze(r, truth, cases, role)
        for parts, table in zip(collected, (spectra, edges, local)):
            parts.append(table)
    for label, parts in zip(('spectra', 'continuity', 'localization'), collected):
        pd.concat(parts).to_csv(out / f'transfer_{label}.csv.gz', index=False, compression={'method': 'gzip', 'mtime': 0})
    frame, record['burgers'] = burgers(burgers_path,
                                       args.runtime / 'datasets/pdebench_burgers_nu0p01',
                                       args.runtime / 'runs/pdebench_burgers_predictor_pilot')
    frame.to_csv(out / 'transfer_burgers.csv.gz', index=False, compression={'method': 'gzip', 'mtime': 0})
    (out / 'transfer_provenance.json').write_text(json.dumps(record, indent=2) + '\n')


if __name__ == '__main__':
    main()
