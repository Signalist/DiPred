"""Validate and bundle a completed development run with portable weight paths."""

import argparse
import gzip
import hashlib
import json
import shutil
import tarfile
from pathlib import Path

from ..core import ARMS, CONFIG, sha
from ..run import candidate_path
from .report import read_csv

TABLES = (
    'paired_comparisons.csv', 'per_seed_segment.csv', 'per_trajectory.csv',
    'per_condition.csv', 'lead_curves.csv', 'costs.csv', 'standalone_inference_costs.csv',
    'mechanism_metrics.csv', 'paired_window_mechanisms.csv',
    'residual_geometry_by_origin.csv', 'residual_geometry_summary.csv',
    'residual_geometry_paired.csv', 'lead_curves.png', 'residual_geometry.png',
    'training_evidence.csv', 'correction_geometry_summary.csv',
    'data_audit.json', 'verification.json', 'artifact_manifest.json',
)
SHARDS = ('native', 'tuning', 'warmup', 'amplitude_control', *(f'formal/{s}' for s in CONFIG['seeds']))


def check_release(run, report):
    findings = json.loads((report / 'verification.json').read_text())
    if (
        findings['status'] != 'verified_full_development_suite'
        or findings['training_seeds'] != CONFIG['seeds']
        or findings['formal_arms'] != len(ARMS) * len(CONFIG['seeds'])
    ):
        raise ValueError('Release requires all three seeds of the registered suite')
    manifest = json.loads((report / 'artifact_manifest.json').read_text())
    if manifest['missing_formal_arms']:
        raise ValueError('Release manifest includes missing arms')
    raw_files = manifest['files']
    root = run.resolve()
    for name, expected in raw_files.items():
        entry = root / name
        if root not in entry.resolve().parents or entry.is_symlink() or not entry.is_file() or sha(entry) != expected:
            raise ValueError(f'Raw artifact differs from manifest: {name}')
    preregistered_weights = {**findings['weights'], **findings['tune_weights']}
    if any(raw_files.get(name) != digest for name, digest in preregistered_weights.items()):
        raise ValueError('Study verification disagrees with the archived weight hashes')

    profile = read_csv(report / 'standalone_inference_costs.csv')
    seeds = CONFIG['seeds']
    methods = tuple(ARMS) + ('CA',)
    actual = {(p['arm'], p['seed']) for p in profile}
    if actual != {('Native', '')} | {(arm, str(seed)) for arm in methods for seed in seeds}:
        raise ValueError('The standalone inference profile is incomplete')
    for row in profile:
        if (
            float(row['sampler_calls_per_window']) != 1
            or float(row['denoiser_calls_per_window']) != 4
            or int(row['windows_per_rollout']) != 20
            or int(row['batch']) != 1
            or int(row['native_conv_linear_macs_per_window']) <= 0
            or ((int(row['corrector_conv_linear_macs_per_window']) > 0) != (row['arm'] != 'Native'))
            or int(row['cuda_peak_allocated_bytes']) <= 0
            or float(row['milliseconds_per_window_median']) <= 0
        ):
            raise ValueError(f'Invalid inference resource receipt: {row}')

    controls = run / 'amplitude_control'
    amplitude = json.loads((controls / 'provenance.json').read_text())
    if amplitude['main_run_sha256'] != raw_files['provenance.json']:
        raise ValueError('Amplitude control uses a different run provenance')
    stages = [tuple(stage) for stage in CONFIG['stages']]
    for seed in seeds:
        folder = candidate_path(controls, 'CA', seed, 0.)
        receipt = json.loads((folder / 'training.json').read_text())
        if (
            receipt['arm'] != 'CA' or receipt['seed'] != seed
            or receipt['lambda'] != 0 or receipt['parameters'] != 30_283
            or [(s['depth'], s['steps']) for s in receipt['stages']] != stages
        ):
            raise ValueError(f'Invalid amplitude control training receipt for seed {seed}')
        for artifact in ('closed_loop.npz', 'common_history.npz', 'cohort.csv'):
            if str(folder.relative_to(run) / artifact) not in raw_files:
                raise ValueError(f'Missing amplitude control artifact {artifact} for seed {seed}')
        for artifact, key in (('model.pt', 'weight_sha256'), ('warmup.pt', 'warmup_sha256')):
            if raw_files.get(str(folder.relative_to(run) / artifact)) != receipt[key]:
                raise ValueError(f'Missing or changed amplitude control weight for seed {seed}')
    return raw_files


def archive(root, entries, out):
    temporary = out.with_suffix('.tmp')
    with temporary.open('wb') as stream, gzip.GzipFile(filename='', mode='wb', fileobj=stream, mtime=0) as data:
        with tarfile.open(mode='w|', fileobj=data) as tar:
            for name in sorted(entries):
                path = root / name
                info = tar.gettarinfo(str(path), arcname=name)
                info.mtime = info.uid = info.gid = 0
                info.uname = info.gname = ''
                info.mode = 0o644
                with path.open('rb') as contents:
                    tar.addfile(info, contents)
    with tarfile.open(temporary, mode='r:gz') as tar:
        verified = {}
        for member in tar:
            with tar.extractfile(member) as contents:
                verified[member.name] = hashlib.sha256(contents.read()).hexdigest()
    if verified != entries:
        raise ValueError(f'Archive content checksum mismatch: {out}')
    temporary.replace(out)
    return {'sha256': sha(out), 'bytes': out.stat().st_size, 'files': len(entries)}


def publish(run, report, destination):
    entries = check_release(run, report)
    destination.mkdir(parents=True, exist_ok=True)
    archives = {}
    covered = {'provenance.json', 'development_selection.json'}
    for prefix in SHARDS:
        matching = {name: digest for name, digest in entries.items() if name.startswith(prefix + '/')}
        if not matching:
            raise ValueError(f'No artifacts for {prefix}')
        name = prefix.replace('/', '-') + '.tar.gz'
        archives[name] = archive(run, matching, destination / name)
        covered.update(matching)
    if covered != set(entries):
        raise ValueError(f'Release paths differ from the verified manifest: {sorted(covered ^ set(entries))}')
    copies = {name: run / name for name in ('provenance.json', 'development_selection.json')}
    copies.update({name: report / name for name in TABLES})
    first_profile = report / 'standalone_inference_costs_initial.csv'
    if first_profile.is_file():
        copies[first_profile.name] = first_profile
    if (run / 'run.log').is_file():
        copies['run.log'] = run / 'run.log'
    for name, source in copies.items():
        output = destination / name
        if source.suffix == '.csv':
            # Match the repository's CSV line-ending policy before hashing release tables.
            output.write_bytes(source.read_bytes().replace(b'\r\n', b'\n'))
        else:
            shutil.copyfile(source, output)
    (destination / 'release_manifest.json').write_text(json.dumps({
        'archives': archives,
        'tables_and_receipts': {name: sha(destination / name) for name in sorted(copies)},
    }, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('report', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    publish(args.run, args.report, args.destination)


if __name__ == '__main__':
    main()
