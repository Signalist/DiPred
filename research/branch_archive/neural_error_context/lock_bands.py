"""Register a fixed secondary frequency experiment independently of the primary candidate."""
import json
from pathlib import Path
from dataset_v5 import file_hash,ROOT
arms=[('signed',42),('band',42),('blend',42),('square',42)]
if __name__=='__main__':
    dst=ROOT/'band_replication_freeze.json'
    if dst.exists() or (ROOT/'replication_cache.json').exists():raise RuntimeError('Already frozen or opened')
    paths=['SCALE_TRANSFER.md','band_transfer.py','band_train.py','band_score.py','band_audit.py','signed/mixed_source/mixed_signed_42_1500.pt']
    import csv
    for arm,i in arms:
        ck=f'band_{arm}_{i}'
        curves=list(csv.DictReader((ROOT/f'{ck}_curve.csv').open()));assert int(curves[-1]['step'])==1500
        paths.extend([ck+'.pt',ck+'_curve.csv'])
    dst.write_text(json.dumps(dict(heads=arms,files={p:file_hash(ROOT/p) for p in paths},primary='unchanged, mixed neural signed seed 42',scope='secondary source-selected experiment targeting physical-source tradeoff. Band conclusions rely on replication, not results used to propose it.'),indent=2)+'\n')
