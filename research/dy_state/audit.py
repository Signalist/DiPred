"""Audit window membership, common training budget and historical replay anchors."""
import argparse
import numpy as np

from ..dy_residual.data import read_json
from .common import ARMS, CFG, OLD, OUT, dataset


def check(protocol, seed):
    folder = OUT/protocol/str(seed)
    receipt = read_json(folder/'training.json')
    sets = [{x[0] for x in receipt[k]} for k in ('fit_cases','validation_cases')]
    assert sets[0].isdisjoint(sets[1])
    assert set(receipt['methods']) == set(ARMS)
    exposures = set()
    for arm,r in receipt['methods'].items():
        assert [c[0] for c in r['candidates']] == CFG['candidates']
        assert sum(s['steps'] for s in r['phase_records']) == 1200
        assert np.isfinite(np.array(r['candidates'])).all() and r['seconds']>0
        exposures.add(r['windows'])
    assert len(exposures)==1
    if protocol=='cross':
        prior = read_json(OLD/'formal'/str(seed)/'fit.json')
        assert all(receipt['shared_stages'][c]['sha256']==prior['stage_'+c]['checkpoint_sha256'] for c in 'AB')
    else:
        # Recreate the split from original fit windows only.
        roles = [dataset(protocol,role)[1] for role in ('fit','selection','assessment')]
        identities = [{c['file'] for c in rows} for rows in roles]
        assert len(set.union(*identities)) == sum(map(len,identities))
        assert sets==identities[:2]
        assert len({frozenset(c['re'] for c in rows) for rows in roles})==1
    print(protocol,seed,'budget and split verified', {k:(r['selected_step'],min(v for _,v in r['candidates']))
          for k,r in receipt['methods'].items()},flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('protocol',choices=['cross','same'])
    p.add_argument('seed',type=int)
    a = p.parse_args()
    check(a.protocol,a.seed)
