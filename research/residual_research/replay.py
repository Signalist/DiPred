"""Audit the published corpus and replay every legal origin in the historical test."""
import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from research.residual_20to20.data import CFG, digest, load, predict_native, roles
from research.residual_20to20.run import load_model
from research.structured_residual.core import Native, SOURCE_PROTOCOL, correction

PUBLISHED = Path('research/residual_20to20/results')
ARMS = ('C0', 'CS', 'CM')


def records(data, test):
    published = json.loads(SOURCE_PROTOCOL.read_text())['records']
    splits = {**roles(), 'test': published['test']}
    for field in ('file', 'group', 'sha256_first200'):
        sets = [{row[field] for row in rows} for rows in splits.values()]
        if sum(map(len, sets)) != len(set.union(*sets)):
            raise ValueError(f'Overlapping trajectory {field} between roles')
    result = {}
    for role, rows in splits.items():
        if role == "test" and not test:
            continue
        result[role] = []
        for row in rows:
            path = data / row['file']
            with h5py.File(path, 'r') as handle:
                expected = (row['frames'], 64, 128)
                if any(handle[channel].shape != expected for channel in ('u', 'v')):
                    raise ValueError(f'Unexpected HDF5 grid: {path}')
                prefix = np.stack([handle[channel][:200, ::2, ::2] for channel in ("u", "v")]).astype(np.float32)
                if hashlib.sha256(prefix.tobytes()).hexdigest() != row["sha256_first200"]:
                    raise ValueError(f"Unexpected source prefix: {path}")
            result[role].append(row)
    return result


def audit_archives(cache):
    manifest = json.loads((PUBLISHED / 'manifest.json').read_text())
    for name, metadata in manifest['archives'].items():
        if digest(PUBLISHED / name) != metadata['sha256']:
            raise ValueError(f'Changed archive: {name}')
        for member, sha256 in metadata['members'].items():
            if digest(cache / 'archive' / member) != sha256:
                raise ValueError(f'Changed archive member: {member}')


@torch.no_grad()
def scores(models, history, base, truth):
    residual = truth - base
    result = {'Native': residual.square().mean((-2, -1)).transpose(1, 2).cpu().numpy()}
    for label, (model, mean, scale) in models.items():
        delta = correction(model, history, history, base, mean, scale)
        result[label] = (base + delta - truth).square().mean((-2, -1)).transpose(1, 2).cpu().numpy()
        if label.endswith('/C0'):
            result[label + '/energy'] = delta.square().mean((-2, -1)).transpose(1, 2).cpu().numpy()
            result[label + '/alignment'] = (delta * residual).mean((-2, -1)).transpose(1, 2).cpu().numpy()
    return result


def audit_replay(cache, data, native, models):
    provenance = json.loads((PUBLISHED / 'provenance.json').read_text())
    assessment = json.loads((PUBLISHED / 'assessment.json').read_text())
    receipt = {'native': native.provenance()}
    for role in ('fit', 'selection', 'assessment'):
        fields, cases = load(data, role, native.mean.device)
        expected = assessment['cases'] if role == 'assessment' else provenance[role]
        if cases != expected:
            raise ValueError(f'Misaligned HDF5 slices in {role}')
        history, truth = fields.split(20, dim=2)
        base = predict_native(native, history)
        expected = torch.load(cache / 'archive' / f'{role}_residual.pt', map_location=native.mean.device)
        error = truth - base - expected
        difference = error.abs().max().item()
        relative_rms = (error.square().mean() / expected.square().mean()).sqrt().item()
        if difference > 1e-4 or relative_rms > 0.002:
            raise ValueError(f'Native replay differs in {role}: {difference}')
        receipt[role] = {'origins': len(cases), 'residual_max_abs_error': difference,
                         'residual_relative_rms_error': relative_rms}
        if role == 'assessment':
            reference = np.load(cache / 'archive' / 'mse.npz')
            replay = scores(models, history, truth - expected, truth)
            equivalent = {k: float(np.max(np.abs(v - reference[k]))) for k, v in replay.items() if k in reference}
            if max(equivalent.values()) > 2e-7:
                raise ValueError(f'Archived scores differ: {equivalent}')
            receipt[role]['checkpoint_mse_max_abs_error'] = equivalent
        if role in ('fit', 'selection'):
            torch.save({'history': history.cpu(), 'truth': truth.cpu(), 'base': base.cpu(), 'cases': cases},
                       cache / f'{role}.pt')
    (cache / 'replay_audit.json').write_text(json.dumps(receipt, indent=2) + '\n')


def stream_test(cache, data, native, models, test, batch, resume=False):
    destination = cache / 'historical-test'
    destination.mkdir(exist_ok=True)
    for row in test:
        case = row['file']
        output = destination / (Path(case).stem + '.npz')
        if output.exists() and not resume:
            raise FileExistsError(output)
        with h5py.File(data / case, 'r') as handle:
            fields = np.stack([handle[v][:, ::2, ::2] for v in ('u', 'v')])
        if not np.isfinite(fields).all():
            raise ValueError(f'Nonfinite HDF5 values in {case}')
        sha256 = hashlib.sha256(fields.tobytes()).hexdigest()
        if output.exists():
            with np.load(output) as previous:
                source = json.loads(str(previous['metadata']))
                expected = np.arange(row['frames'] - 39)
                if source != {**row, 'downsampled_sha256': sha256} or not np.array_equal(previous['starts'], expected):
                    raise ValueError(f'Existing test cache disagrees with the protocol: {output}')
            print(case, len(expected), 'preserved', flush=True)
            continue
        fields = torch.from_numpy(fields).float().to(native.mean.device)
        all_scores, pred = {}, []
        starts = torch.arange(row['frames'] - 39, device=fields.device)
        window = torch.arange(40, device=fields.device)
        for ids in starts.split(batch):
            sample = fields[:, ids[:, None] + window].transpose(0, 1).contiguous()
            history, truth = sample.split(20, dim=2)
            base = native(history.contiguous())
            pred.append(base.cpu().numpy())
            for name, value in scores(models, history, base, truth).items():
                all_scores.setdefault(name, []).append(value)
        payload = {name: np.concatenate(parts) for name, parts in all_scores.items()}
        with output.with_suffix('.tmp').open('wb') as handle:
            np.savez(handle, **payload, base=np.concatenate(pred), starts=starts.cpu().numpy(),
                     metadata=json.dumps({**row, 'downsampled_sha256': sha256}))
        output.with_suffix('.tmp').replace(output)
        print(case, len(starts), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('cache', type=Path)
    parser.add_argument('--batch', type=int, default=48)
    parser.add_argument('--test', action='store_true')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    splits = records(args.data, args.test)
    audit_archives(args.cache)
    native = Native()
    models = {f'{seed}/{arm}': load_model(args.cache / 'archive' / 'trained' / str(seed) / arm / 'model.pt', 'cuda')
              for seed in CFG['seeds'] for arm in ARMS}
    if args.test:
        stream_test(args.cache, args.data, native, models, splits['test'], args.batch, args.resume)
    else:
        audit_replay(args.cache, args.data, native, models)


if __name__ == '__main__':
    main()
