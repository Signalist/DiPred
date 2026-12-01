"""Reconcile prior Forecast artifacts with both Corrector freezes, using typed record IDs."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

OUT = Path(__file__).resolve().parent / 'results'
DOMAINS = ('cylinder', 'controlled_cylinder', 'foil', 'fsi')


def audit(runtime):
    evidence = {}
    five = Path('runs/five_pde_reliability_20261114')
    recover = Path('runs/recoverability_20261118')

    def artifact(path):
        absolute = runtime / path
        evidence[str(path)] = hashlib.sha256(absolute.read_bytes()).hexdigest()
        return absolute

    def json_file(path):
        return json.loads(artifact(path).read_text())

    def checkpoint(path):
        return torch.load(artifact(path), map_location='cpu', weights_only=False)

    prior = json_file(five / 'splits.json')
    assert prior['dataset'] == 'real'
    rows = {}

    def record(domain, kind, file):
        key = (domain, kind, file)
        if key not in rows:
            rows[key] = dict(domain=domain, kind=kind, file=file, re=float(file.split('_')[0].split('.h5')[0]),
                             roles=set(), corrector_prior=set(), original_stationary_backbone_train=False,
                             forecast_split='', prepared_field=False, backbone_pool=False,
                             normalization_all_frames=False, risk_training_windows=0, validation=False,
                             calibration=False, evaluated=False, noise_audit=False, recoverability_transfer=False)
        return rows[key]

    for domain in DOMAINS:
        split = prior['scenarios'][domain]
        weights = checkpoint(five / 'backbones' / domain / 'model.pt')
        train = set(weights['train_ids'])
        norm = json_file(five / ('normalization_' + domain + '.json'))
        assert norm['stats'] == 'training trajectories only, all their frames'
        assert norm['count_per_channel'] == 32 * 64 * sum(r['frames'] for r in split if r['id'] in train)
        risk = Counter(json_file(five / 'risk_data' / domain / 'complete.json')['ids'])
        dev = set(json_file(five / 'validation' / (domain + '.json'))['trajectory_ids'])
        cal = set(checkpoint(five / 'calibration' / domain / 'X_42.pt')['ids'])
        scored = {r['id'] for r in checkpoint(five / 'evaluated' / domain / 'X_42.pt')['records']}
        noise = json_file(five / 'noise_audit' / (domain + '.json'))['development_trajectory']
        for role, found in [('train', train), ('development', dev), ('calibration', cal), ('test', scored)]:
            assert found == {r['id'] for r in split if r['split'] == role}, (domain, role)
        assert set(risk) <= train
        for r in split:
            assert r['shard'].startswith(domain + '/hf_dataset/real/')
            file = r['id']
            row = record(domain, 'real', file)
            name = hashlib.sha256(file.encode()).hexdigest()[:16] + '.npy'
            array = np.load(runtime / five / 'fields' / domain / name, mmap_mode='r')
            assert array.shape == (r['frames'], 2, 32, 64)
            row.update(forecast_split=r['split'], prepared_field=True, backbone_pool=file in train,
                       normalization_all_frames=file in train, risk_training_windows=risk[file],
                       validation=file in dev, calibration=file in cal, evaluated=file in scored,
                       noise_audit=file == noise)

    provenance = json_file(recover / 'cross_scene_provenance.json')
    ids = {(r['scene'], r['file']) for r in provenance['records']}
    with artifact(recover / 'cross_scene_trajectories.csv').open() as file:
        scored = {(r['scene'], r['file']) for r in csv.DictReader(file)}
    assert ids == scored
    for domain, qualified in ids:
        label, file = qualified.split(':')
        assert domain == label and (domain, 'real', file) in rows
        rows[domain, 'real', file]['recoverability_transfer'] = True

    ledger = json.loads((OUT / 'ledger.json').read_text())
    for domain, history in ledger['history'].items():
        for key in ('prior_long', 'prior_conditional'):
            for file in history[key]:
                record(domain, 'real', file)['corrector_prior'].add(key)
    for file in ledger['stationary_backbone_train']:
        record('cylinder', 'real', file)['original_stationary_backbone_train'] = True
    supplement = json.loads((OUT / 'followup_freeze.json').read_text())
    for roles in (ledger['roles'], supplement['roles']):
        for role, cases in roles.items():
            for case in cases:
                record(case['domain'], case['kind'], case['file'])['roles'].add(role)

    summaries = defaultdict(Counter)
    for key, row in sorted(rows.items()):
        for role in row['roles']:
            counts = summaries[role]
            counts['records'] += 1
            counts[row['forecast_split'] or 'no_typed_match'] += 1
            counts['risk_training_records'] += int(row['risk_training_windows'] > 0)
            counts['recoverability_transfer'] += int(row['recoverability_transfer'])
        for field in ('roles', 'corrector_prior'):
            row[field] = '|'.join(sorted(row[field]))
    with (OUT / 'prior_workspace_usage.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(next(iter(rows.values()))), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows[k] for k in sorted(rows))
    for name in ('prepare_data.py', 'train_backbone.py', 'evaluate.py'):
        artifact(Path('five_pde_reliability') / name)
    result = dict(dataset_revision=prior['source_revision'], data_kind=prior['dataset'],
                  scope='Two adjacent Forecast runs and original Corrector manifests. Absence is not proof of non-use.',
                  typed_records=len(rows), roles=summaries, evidence_sha256=evidence)
    (OUT / 'prior_workspace_usage.json').write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(json.dumps(summaries, indent=2, sort_keys=True))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--forecast-runtime', type=Path, required=True)
    audit(p.parse_args().forecast_runtime)
