"""Pin remote studies by commit. Registry and timing checks do not load any held forecast labels."""
import hashlib
import os
import subprocess
import h5py
import numpy as np
from .core import *
from .data import inventory
from research.simpleres_regression.data import RAW

def main():
    dy=Path(os.environ.get('DIPRED_DY_ROOT',ROOT.parent/'DiPred-DY'))
    checks={}
    for root,commit,name in [(ROOT,CFG['source_TS'],'research/residual_mechanism/REPORT.md'),
            (dy,CFG['source_DY'],'research/pulse_sign/README.md'),(dy,CFG['updated_DY'],'research/history_defect/REPORT.md'),
            (ROOT,CFG['source_wake'],'research/wake_displacement/RESULTS.md')]:
        raw=subprocess.check_output(['git','-C',str(root),'show',f'{commit}:{name}'])
        checks[commit]=dict(path=name,sha256=hashlib.sha256(raw).hexdigest())
    source=json.loads((ROOT/'results/residual_dynamics/protocol.json').read_text())['records']['train']
    hist={r['file'] for r in source}
    splits={k:sorted({r['file'] for r in inventory(k)}) for k in ('fit','selection','locked12','historical22','short_extra')}
    assert len(set().union(*[set(v) for v in splits.values()]))==sum(map(len,splits.values()))
    with h5py.File(RAW/'7575_0.h5') as a,h5py.File(RAW/'6300_0.h5') as b:
        dup={k:bool(np.array_equal(a[k][:],b[k][:])) for k in ('u','v','t')}
    assert all(dup.values())
    native_registry=json.loads((ROOT/'metadata/manifest.json').read_text())['files']
    short_native_splits=[k for k,rows in native_registry.items() if any(r['file']=='24150_20.h5' for r in rows)]
    old=ROOT/'Corrector-no-gt/models/nnfree_s20_seed42_r1.pt'
    write_json(OUT/'sources.json',dict(commits=checks,splits=splits,available_hdf5=len(list(RAW.glob('*.h5'))),
        duplicate_7575_0_equals_6300_0=dup,short_extra_native_splits=short_native_splits,archival_corr_files=sorted(hist),
        archival_overlap={k:len(set(v)&hist) for k,v in splits.items()},corr_weights=digest(old),
        weights318=json.loads((LONG/'trajectory-lock.json').read_text()),detach318=json.loads((LONG/'trajectory-detach-lock.json').read_text()),original_directs=json.loads((LONG/'lock.json').read_text())['weights'],
        frozen_native=Native().provenance(),restored_simple=json.loads((ROOT/'research/simpleres_regression/results/extended-lock.json').read_text())['weights']))
if __name__=='__main__':main()
