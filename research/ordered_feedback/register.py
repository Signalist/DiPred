"""Register source identities without scoring the outer trajectories."""
import hashlib
import json
from pathlib import Path
import subprocess
from research.long_residual_innovation.data import inventory, RAW
from research.long_residual_innovation.core import ROOT, LONG
import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
RESULT = HERE / 'results'
CACHE = ROOT / '.cache/ordered-feedback'
SEEDS = [42, 7, 109]
BASES = ['native', 'simple', 'mean318', 'archived_direct', 'free_fresh', 'split', 'corr', 'affine', 'affine_mask']
EXTRA_B = ['stack','P0','P1','P2'] + [k+'_reset' for k in ('mean318','archived_direct','free_fresh','split','corr')]
ROLES = ['fit','selection','locked12','historical22']

def sha(data):
    return hashlib.sha256(data).hexdigest()

def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')

def read(path):
    return json.loads(path.read_text())

def main():
    RESULT.mkdir(exist_ok=True)
    cases = {}
    owners = {}
    for role in ROLES:
        rows = inventory(role)
        # One registered origin per fit file, both historical origins elsewhere.
        if role == 'fit':
            rows = list({r['file']:r for r in reversed(rows)}.values())[::-1]
        for name in sorted({r['file'] for r in rows}):
            with h5py.File(RAW/name) as f:
                uv = np.stack([f[k][:,::2,::2] for k in ('u','v')]).astype('f')
                assert np.allclose(np.diff(f['t'][:].ravel()), .02, rtol=0, atol=3e-6)
                content = sha(uv.tobytes())
            assert content not in owners, (name, owners.get(content))
            owners[content] = name
            for r in rows:
                if r['file'] == name:
                    assert sha(uv[:,:200].tobytes()) == r['sha256_first200']
                    i = r['start']
                    assert sha(uv[:,i:i+220].tobytes()) == r['sha256']
                    r.update(full_velocity_sha=content, window_sha=sha(uv[:,i:i+200].tobytes()))
        cases[role] = rows
    paths = ['research/autoresearch_error_context/'+p for p in ('SOURCES.lock.json','candidate_lock.json','frozen_eval/splits.json','REPORT.md','predict_prefix.py')]
    paths += ['research/long_residual_innovation/'+p for p in ('results/study-lock.json','REPORT.md','predict.py','pulse.py','score.py')]
    paths += ['research/realized_gain/results/lock.json','reliability/checkpoints/current.pt']
    save(HERE/'source-lock.json',dict(commit='4da89ba68b6af27dce325e604db9dea4da7ebf8d',paths={p:sha((ROOT/p).read_bytes()) for p in paths},cases=cases,
        dedup='Full downsampled physical u/v hash and historical per-origin hashes checked. The registered duplicate 7575_0 is excluded.'))
    save(HERE/'protocol.json',dict(seeds=SEEDS, baselines=BASES, extra_B=EXTRA_B,
        initial=20,blocks=9,horizon=180,primary='whole-file equal weight MSE over both channels and all 180 frames',
        tail='last three blocks', controls=['direct','mean','shuffle','raw_pair','mask','phase','spatial'], primary_candidate='ordered',
        success='Each protocol separately: at least 3% MSE improvement vs minimum source-validation baseline on locked12, paired whole-file 95% bootstrap lower bound >0, positive centered dynamic and last-60 gains. Ordered mechanism additionally must beat raw_pair, mean, shuffle and mask; recurrence must beat direct. historical22 is a separate replication panel.',
        scope='Fit and select are disjoint by file. Both external panels were used by historical research. No system-independent validation. Report seed-specific results and average within file over seeds and origins.'))
if __name__ == '__main__':
    main()
