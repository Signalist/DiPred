"""Recompute the first archived real batch and compare all three stopping runs."""
import gzip
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from research.residual_mechanism.common import base_model
from .data import ARCHIVE, HERE, RESULT, Source, configure, groups, load_model, read
from .entry import first_window_folder
from .experiment import checked, issue_thresholds, run_id


def verify():
    configure()
    role, seed = 'locked12', 42
    origin, _, files = next(groups(role))
    eps = read(HERE / 'thresholds.json')['epsilon_physical']
    settings = read(HERE / 'settings.json')
    model = load_model(seed)
    simple = base_model(seed)
    simple[0].eval().requires_grad_(False)
    checks = []
    with Source(role, seed).open(files) as src, TemporaryDirectory() as tmp:
        for j in (1, 2):
            h = src.observed(origin + 20*j)
            prev, base = src.issued(j-1, 'raw'), src.issued(j, 'raw')
            folders = {e:Path(tmp)/str(j)/str(e) for e in eps}
            entry = first_window_folder(role, seed, 0) if j == 1 else None
            issue_thresholds(folders, model, simple, h, prev, base, files, j, seed, settings, entry)
            for e, folder in folders.items():
                old = ARCHIVE/run_id(e)/role/str(seed)/'0'/str(j+1)
                scalar, joint = checked(old, e), checked(folder, e)
                for key in ('archive_sha', 'simple_sha', 'ensembles_sha'):
                    assert scalar[key] == joint[key], (j,e,key)
                with gzip.open(old/'trace.csv.gz','rb') as a, gzip.open(folder/'trace.csv.gz','rb') as b:
                    assert a.read() == b.read()
                for a, b in zip(scalar['rows'],joint['rows']):
                    assert {k:v for k,v in a.items() if 'seconds' not in k} == {
                        k:v for k,v in b.items() if 'seconds' not in k}
                checks.append(dict(role=role, seed=seed, window=j+1, epsilon=e,
                                   paths=len(joint['rows']), fields_sha=joint['archive_sha'],
                                   ensembles_sha=joint['ensembles_sha'], trace_identical=True))
    pd.DataFrame(checks).to_csv(RESULT/'joint-replay.csv',index=False)
    print('Identical scalar and joint publications, traces and decisions for', sum(c['paths'] for c in checks))

if __name__ == '__main__':
    verify()
