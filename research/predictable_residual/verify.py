"""Validate release coverage, archive identity and core numeric invariants."""
import argparse
import hashlib
import json
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

from research.residual_20to20.data import digest
from research.structured_residual.core import SOURCE_PROTOCOL
from .protocol import PRIOR
from .train import ARMS, SEEDS


def require(test, message):
    if not bool(test):
        raise ValueError(message)


def verify(report):
    stats = report/'statistics'
    manifest = json.loads((stats/'study_artifacts.json').read_text())
    frozen = json.loads((stats/'freeze.json').read_text())
    archive = stats/'study_artifacts.tar.gz'
    require(digest(archive) == manifest['archive_sha256'], 'Archive digest')
    with tarfile.open(archive) as tar:
        require(set(tar.getnames()) == set(manifest['members']), 'Archive membership')
        for path, expected in manifest['members'].items():
            require(hashlib.sha256(tar.extractfile(path).read()).hexdigest() == expected, path)
        expected_weights = {f'models/{arm}-{seed}.{suffix}'
                            for arm in ARMS for seed in SEEDS for suffix in ('pt','json')}
        require(expected_weights <= set(tar.getnames()), 'All registered model receipts and checkpoints')
    for path, expected in frozen['checksums'].items():
        if path in manifest['members']:
            require(manifest['members'][path] == expected, f'Frozen artifact changed: {path}')
        elif path.startswith('code/'):
            require(digest(Path(__file__).with_name(Path(path).name)) == expected, f'Frozen code changed: {path}')
    require(digest(stats/'selection_all.csv') == frozen['selection_sha256'], 'Selection table changed')
    coverage = json.loads((stats/'coverage.json').read_text())
    require(coverage == json.loads((PRIOR/'full_test_coverage.json').read_text()), 'Coverage ledger changed')
    official = json.loads(SOURCE_PROTOCOL.read_text())['records']['test']
    require(len(coverage) == 12 and [x['file'] for x in coverage] == [x['file'] for x in official], 'Test files')
    require(sum(x['origins'] for x in coverage) == 9948, 'Test origins')
    attr = pd.read_csv(stats/'attribution.csv.gz')
    require(set(attr.file) == {x['file'] for x in coverage}, 'Per-trajectory evidence')
    for arm in (f'M{k}' for k in range(6)):
        subset = attr.query('arm == @arm and dimension == "field"')
        require(len(subset) == 12*2*20*(1 if arm == 'M0' else len(SEEDS)), f'Field coverage for {arm}')
        require(set(subset.lead) == set(range(1,21)), 'Lead coverage')
        require(set(subset.channel) == {'u','v'}, 'Physical channels')
    require(np.isfinite(attr[['mse','r2','two_A','Q']]).all().all(), 'Nonfinite score')
    require(np.allclose(attr.mse,attr.r2-attr.two_A+attr.Q,rtol=2e-6,atol=2e-11), 'MSE attribution')
    old = pd.read_csv(PRIOR/'test_paired.csv')
    old_value = old[(old.method=='C0') & (old.reference=='Native') & (old.lead_start==1) &
                    (old.lead_end==20)].iloc[0]
    result = pd.read_csv(stats/'paired.csv').query('arm == "M1" and reference == "M0" and lead == 0').iloc[0]
    require(np.isclose(old_value.mse, result.mse, atol=2e-10,rtol=0), 'Published C0 replay MSE')
    require(np.isclose(old_value.reference_mse, result.reference_mse, atol=2e-10,rtol=0),
            'Published Native replay MSE')
    for fig in ('failure_mechanism','field_u','field_v','observable','phase_oracle','final_mse','final_gain_pct'):
        for ext in ('pdf','png'):
            require((report/'figures'/f'{fig}.{ext}').stat().st_size > 1024, f'Incomplete figure: {fig}.{ext}')
    print('Verified the frozen artifacts, all historical origins, MSE identity, baselines, and 14 rendered figures.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report',type=Path)
    args=parser.parse_args()
    verify(args.report)


if __name__=='__main__':
    main()
