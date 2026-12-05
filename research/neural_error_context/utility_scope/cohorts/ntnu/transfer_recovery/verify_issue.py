"""Audit a completed eight-record issue against the physical validity and frozen score inputs."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
NTNU = HERE.parent
RESULTS = NTNU.parent.parent / 'reverse_observer'


def sha(path):
    with path.open('rb') as f:
        d = hashlib.sha256()
        for chunk in iter(lambda: f.read(4 << 20), b''):
            d.update(chunk)
    return d.hexdigest()


def main():
    records = json.loads((NTNU / 'reservation.json').read_text())['records']
    issuance = json.loads((NTNU / 'ntnu_cache.json').read_text())
    assert issuance['binding'] == sha(NTNU / 'ntnu_binding.json')
    assert len(records) == len(issuance['records']) == 8
    keep = set()
    coverage = []
    for source, issued in zip(records, issuance['records']):
        assert issued['registered_identity'] == source['file']
        assert issued['source_member'] == source['replicate']
        assert [r['origin'] for r in issued['coverage']] == source['origins']
        valid = [r['origin'] for r in issued['coverage'] if r['keep']]
        assert valid == issued['eligible_origins']
        assert issued['forecasts'] == len(valid) and issued['denoises'] == 4 * len(valid)
        for check in issued['coverage']:
            assert check['keep'] == (check['minimum_measured_area'] >= .5)
            coverage.append(dict(file=source['file'], member=source['replicate'], **check))
        keep.update((source['file'], o) for o in valid)

    outputs = {}
    for kind, index, value in (('point','lead','mse'), ('probability','query','crps')):
        path = RESULTS / ('ntnu_' + kind + '.csv.gz')
        table = pd.read_csv(path)
        assert set(zip(table.file, table.origin)) == keep
        assert not table.duplicated(['file','origin','arm',index]).any()
        assert np.isfinite(table[value]).all()
        if keep:
            keys = table[['arm',index]].drop_duplicates()
            assert len(table) == len(keep) * len(keys)
            if kind == 'point':
                assert set(keys.lead) == set(range(1,21))
                assert keys.groupby('arm').size().eq(20).all()
            else:
                assert keys.groupby('arm').size().eq(keys['query'].nunique()).all()
        outputs[kind] = dict(sha256=sha(path), rows=len(table), methods=table.arm.nunique())
    receipt = dict(binding=issuance['binding'], archives=len(records), coverage=coverage,
                   eligible_windows=len(keep), ineligible_windows=16-len(keep),
                   forecasts=len(keep), denoises=4*len(keep), outputs=outputs)
    (HERE / 'verified_issue.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))


if __name__ == '__main__':
    main()
