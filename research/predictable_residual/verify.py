"""Validate release coverage, archive identity and core numeric invariants."""
import argparse
import hashlib
import json
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

from .records import read_stats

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
    attr = read_stats(stats,'attribution')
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
    rollout = read_stats(stats,'autonomous_180')
    require(len(rollout) == 224640 and set(rollout.lead) == set(range(1,181)),
            'Closed-loop trace completeness')
    require(set(rollout.start) == {0,200,400,600} and set(rollout.file) == set(attr.file),
            'Closed-loop origins')
    for arm, count in [('M0',1),('M1',3),('M2',3),('M5',3),('M5_native_feedback',3)]:
        subset = rollout[rollout.arm==arm]
        require(len(subset)==12*4*180*2*count and subset.seed.nunique()==count,
                f'Closed-loop seed and Lead coverage: {arm}')
    first = rollout.query('window == 1 and arm in ["M5","M5_native_feedback"]')
    means = first.groupby('arm').mse.mean()
    require(np.isclose(means.M5,means.M5_native_feedback,rtol=0,atol=1e-11),
            'Feedback ablation should share the same first forecast')
    require(np.isfinite(rollout[['mse','velocity_energy','true_energy','bias','Q']]).all().all(),
            'Nonfinite closed-loop metric')
    for fig in ('failure_mechanism','field_u','field_v','observable','phase_oracle','final_mse','final_gain_pct','autonomous_180'):
        for ext in ('pdf','png'):
            require((report/'figures'/f'{fig}.{ext}').stat().st_size > 1024, f'Incomplete figure: {fig}.{ext}')
    print('Verified the frozen artifacts, all historical origins, MSE identity, baselines, closed-loop traces, and 16 rendered figures.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report',type=Path)
    args=parser.parse_args()
    verify(args.report)


if __name__=='__main__':
    main()
