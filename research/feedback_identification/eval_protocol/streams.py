"""Checked adapter for immutable Open prediction archives, without candidate label access."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT/'research/output_calibration/results'
CACHE = Path(os.environ.get('DIPRED_SOURCE_CACHE',Path(subprocess.check_output(
    ['git','rev-parse','--git-common-dir'],text=True).strip()).resolve().parent/'.cache'))
PACK = ROOT/'.cache/feedback-inputs'
MANIFEST = json.loads((HERE/'manifest.json').read_text())

def sha(data):
    return hashlib.sha256(data).hexdigest()

def flat(a):
    return a.reshape(10,2,20,2048).transpose(0,2,1,3).reshape(200,2,2048)

def index(folder):
    parent = 'identified_state' if folder=='identified-state' else 'output_calibration'
    table = pd.read_csv(ROOT/'research'/parent/'results/cache-index.csv.gz')
    return dict(zip(table.path,table.iloc[:,-1]))

INDICES = {k:index(k) for k in ['identified-state','output-calibration']}

def issues(row,seed):
    role,name = row['role'],row['name']
    parent = 'output-calibration' if role in ('fit','selection','final') else 'identified-state'
    receipts = OUT/'scores'/role/str(seed)/(name+'.csv.gz')
    assert sha(receipts.read_bytes())==row['receipts'][str(seed)]
    table = pd.read_csv(receipts)
    prior = np.memmap(CACHE/'output-calibration/issued'/role/str(seed)/(name+'.f32'),'f4','r').reshape(-1,10,2,20,2048)
    previous = None
    for k,rows in table.groupby('k'):
        rec = rows.set_index('arm').loc['prior']
        assert rec.labels_before==200*k and (rows.snapshot==rec.snapshot).all()
        cond = Path('conditions')/role/name/(str(k)+'.npz')
        source = CACHE/parent/cond
        dest = PACK/role/name/(str(k)+'.npy')
        # Small local copy of H and its digest. Bind the copy to its upstream receipt.
        key = dest.with_suffix('.json')
        if not key.exists():
            dest.parent.mkdir(parents=True,exist_ok=True)
            assert sha(source.read_bytes())==rec.snapshot==INDICES[parent][str(cond)]
            with np.load(source) as snap:
                h = snap['H'].reshape(2,20,2048).transpose(1,0,2).copy()
                assert bool(snap['valid'].item())==bool(k)
                assert np.isclose(snap['clock'].ravel()[-1],rec.issue,atol=2e-5)
                assert sha(snap['B'].tobytes())==rows.set_index('arm').loc['Native','issued']
            np.save(dest,h)
            key.write_text(json.dumps([rec.snapshot,sha(dest.read_bytes())]))
        assert json.loads(key.read_text())==[rec.snapshot,sha(dest.read_bytes())]
        h = np.load(dest)
        if previous is not None:
            np.testing.assert_allclose(h,previous[-20:],rtol=0,atol=2e-7)
        field = prior[int(rec.offset)]
        assert sha(field.tobytes())==rec.issued
        ref = flat(field)
        yield k,h,previous,ref,rec,rows
        # Iterator resumes only after the evaluator archives the completed issue.
        previous = label(parent,role,name,k)

def label(parent,role,name,k):
    path = Path('conditions')/role/name/(str(k)+'-label.npy')
    p = CACHE/parent/path
    assert sha(p.read_bytes())==INDICES[parent][str(path)]
    return flat(np.load(p))

def truth(row,k):
    role = row['role']
    return label('output-calibration' if role in ('fit','selection','final') else 'identified-state',
                 role,row['name'],k)

