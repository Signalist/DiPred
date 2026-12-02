"""Audit split custody and byte-level input identities without decoding held-out files."""

import argparse
import csv
import hashlib
import io
import json
import os
import subprocess
from pathlib import Path

import h5py
import numpy as np

from ..core import CONFIG, ROOT, SOURCE_PROTOCOL, sha


def historical_blob(path):
    ref = CONFIG['corr_commit']
    return subprocess.check_output(['git', 'show', f'{ref}:{path}'], cwd=ROOT)


def audit(data, output):
    receipt_path = 'Corrector-no-gt/wake_audit/results/record_history.csv'
    old = historical_blob(receipt_path)
    ledger = {
        row['file']: row for row in csv.DictReader(io.StringIO(old.decode()))
        if row['domain'] == 'original_NACA4418'
    }
    source = json.loads(SOURCE_PROTOCOL.read_text())
    split = {row['file']: (kind, row) for kind, records in source['records'].items() for row in records}
    groups = {kind: {row['group'] for row in records} for kind, records in source['records'].items()}
    for a, b in (('train', 'development'), ('train', 'test'), ('development', 'test')):
        if groups[a] & groups[b]:
            raise ValueError(f'Group overlap: {a} / {b}')
    reads = {}
    for file, (kind, record) in split.items():
        if kind == 'test':
            continue
        with h5py.File(data / file, 'r') as handle:
            values = np.stack([handle[name][:200, ::2, ::2] for name in ('u', 'v')]).astype(np.float32)
        identity = hashlib.sha256(values.tobytes()).hexdigest()
        if identity != record['sha256_first200']:
            raise ValueError(f'Physical-data identity mismatch: {file}')
        reads[file] = identity
    inventory = []
    for path in sorted(data.glob('*.h5')):
        file = path.name
        kind, _ = split.get(file, ('outside_active_protocol', None))
        prior = ledger.get(file, {})
        inventory.append({'file': file, 'split': kind, 'verified_train_dev_prefix_sha256': reads.get(file),
                          'historical_role': prior.get('prior_roles'), 'original_backbone_fit': prior.get('backbone_train')})
    out = {
        'record_history_corr_path': receipt_path,
        'record_history_sha256': hashlib.sha256(old).hexdigest(),
        'base_split_sha256': sha(SOURCE_PROTOCOL),
        're_groups_by_split': {k: sorted(v) for k, v in groups.items()},
        'verified_prefixes': len(reads),
        'held_out_h5_files_opened': 0,
        'local_files': len(inventory),
        'local_files_with_prior_inventory': sum(x['historical_role'] is not None for x in inventory),
        'inventory': inventory,
    }
    output.write_text(json.dumps(out, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--data', default=os.environ.get('DIPRED_DATA_ROOT'),
                        required='DIPRED_DATA_ROOT' not in os.environ, type=Path)
    args = parser.parse_args()
    audit(args.data, args.out)


if __name__ == '__main__':
    main()
