"""Seal models, source data roles, implementation, hypotheses and independent record identifiers."""
import argparse
import json
from pathlib import Path
from flow import SOURCE,PROTOCOL as OLD_PROTOCOL
from residual_evolution.external import dependencies as legacy_dependencies
from .acquire import checksum
from .io_data import ROOT, RESULTS, WEIGHTS,SEEDS,role_ids
from .targets import design,cache_confirm,COHORTS

SEAL=RESULTS/'freeze.json'
FILES=('PROTOCOL.md','acquire.py','io_data.py','backbone.py','correction.py','targets.py',
       'evaluate.py','analyze.py','freeze.py')


def assets():
    paths=[ROOT/n for n in FILES]+sorted((ROOT/'vendor').glob('*'))
    paths+=sorted(WEIGHTS.glob('*.pt'))+sorted(WEIGHTS.glob('*.json'))
    paths+=list(RESULTS.glob('train_*_sources.json'))
    assert len(list(WEIGHTS.glob('*.pt')))==6 and len(list(WEIGHTS.glob('*.json')))==6
    files={str(p.relative_to(ROOT)):checksum(p,'sha256') for p in paths if p.is_file()}
    older=legacy_dependencies()
    older.update({str(p.relative_to(SOURCE)):checksum(p,'sha256') for p in
                  (SOURCE/'reliability/networks.py',SOURCE/'reliability/backbone.py',OLD_PROTOCOL)})
    return dict(long_piv=files,original=older)


def verify(value):
    assert value['assets']==assets(), 'Frozen implementation or models differ'
    for d in ('naca','cylinder'):
        row_ids=set(role_ids(d,'train'))
        assert len(row_ids)==46 and not row_ids.intersection(r['file'] for r in value['cohorts'][d])


def verified():
    value=json.loads(SEAL.read_text())
    verify(value)
    return value


def seal():
    value=dict(parent='6283917efeadc91c2b111040c804b7085f1bffad',
               realpde_hf_revision='0ae4426085d250787f96d5456bc0d30ce5f277d2',
               zenodo='10.5281/zenodo.20765567',
               fno_revision='3b6bc307c63c64057d0496753bf1af5f44ac5108',
               seeds=SEEDS,observations=20,block=20,horizon=800,
               primary='cylinder FNO trained on disjoint cylinder runs: mean200 and tail200; plus/minus and center/native',
               direction_controls=['energy','shuffle','early','late','common_plus vs common_minus'],
               cohorts=design(),assets=assets())
    verify(value)
    data=json.dumps(value,indent=2)+'\n'
    if SEAL.exists():
        assert SEAL.read_text()==data
    else:
        SEAL.write_text(data)
    print([(d,len(rows),len({r['re'] for r in rows})) for d,rows in value['cohorts'].items()])


if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('action',choices=['seal','check','cache'])
    arg.add_argument('--domains',nargs='+',default=COHORTS)
    p=arg.parse_args()
    if p.action=='seal':
        seal()
    elif p.action=='check':
        verified()
    else:
        for d in p.domains:
            cache_confirm(d,verified())
            print('cached',d,flush=True)
