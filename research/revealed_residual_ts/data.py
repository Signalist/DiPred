"""Physical windows and a replayable tape of raw forecasts issued before revelation."""
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import h5py
import numpy as np
import torch
from research.residual_mechanism.common import ROOT,configure,write_json
from research.residual_20to20.data import digest,roles
from research.simpleres_regression.data import RAW
from research.structured_residual.core import Native

HERE=Path(__file__).resolve().parent
OUT=Path(os.environ.get('DIPRED_REVEAL_RESULTS',HERE/'results'))
CACHE=Path(os.environ.get('DIPRED_REVEAL_CACHE',ROOT/'.cache/revealed-residual-ts'))
CFG=json.loads((HERE/'protocol.json').read_text())
for folder in (OUT,CACHE):folder.mkdir(parents=True,exist_ok=True)

@contextmanager
def panel_lock(phase,role,seed):
    folder=CACHE/'locks'
    folder.mkdir(exist_ok=True)
    with (folder/f'{phase}-{role}-{seed}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        yield

def fingerprint(x):
    return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()

def records(role):
    manifest=json.loads((ROOT/'metadata/manifest.json').read_text())['files']
    if role=='historical22': rows=manifest['test']+manifest['calibration']
    elif role=='short':rows=[r for r in manifest['train'] if r['file']=='24150_20.h5']
    else:rows=roles()[{'locked12':'assessment'}.get(role,role)]
    return sorted(rows,key=lambda v:v['file'])

def layout(role,row):
    start=0 if role in ('fit','short') else 40
    return start,min(40 if role=='fit' else 30,(row['frames']-start)//20-1)

def field(source,start):
    a=np.stack([source[k][start:start+20,::2,::2] for k in ('u','v')]).astype(np.float32)
    if a.shape!=(2,20,32,64) or not np.isfinite(a).all():raise ValueError('Invalid physical window')
    return torch.from_numpy(a)

def prepare(role):
    configure()
    if role not in ('fit','selection') and not (OUT/'fixed-lock.json').exists():
        raise RuntimeError('Freeze stage I before opening held streams')
    native=Native(); entries=[]
    for row in records(role):
        start,n=layout(role,row)
        path=CACHE/(role+'-'+row['file']+'.pt')
        with h5py.File(RAW/row['file']) as src:
            times=src['t'][start:start+20*(n+1)].reshape(-1)
            assert np.allclose(np.diff(times),.02,rtol=0,atol=3e-6)
            h=field(src,start);windows=[h];pred=[];ids=[]
            for k in range(n):
                b=native(h[None].cuda())[0].cpu()
                pred.append(b.clone())  # Archive the exact native output before reading the target block.
                ids.append(dict(start=start+20*k,history=fingerprint(h),issued_raw=fingerprint(b)))
                h=field(src,start+20*(k+1));windows.append(h)
            state=dict(w=torch.stack(windows),b=torch.stack(pred),records=ids)
            tmp=path.with_suffix('.tmp');torch.save(state,tmp);tmp.replace(path)
        entries.append(dict(**row,origin=start,windows=n,cache=path.name,physical=fingerprint(state['w']),
                            issued=fingerprint(state['b']),issues=ids))
    write_json(OUT/f'data-{role}.json',dict(role=role,files=entries,native=native.provenance(),batch=1))
    print(role,len(entries),sum(v['windows'] for v in entries),flush=True)

def tape(role,row):
    receipt=json.loads((OUT/f'data-{role}.json').read_text())
    entry=next(r for r in receipt['files'] if r['file']==row['file'])
    z=torch.load(CACHE/entry['cache'],map_location='cpu')
    assert fingerprint(z['w'])==entry['physical'] and fingerprint(z['b'])==entry['issued']
    return z

def pairs(role):
    banks=[[] for _ in range(4)]
    for row in records(role):
        z=tape(role,row);w,b=z['w'],z['b']
        for bank,v in zip(banks,(w[1:-1],b[:-1],b[1:],w[2:])):bank.append(v)
    return tuple(torch.cat(v).cuda() for v in banks)

if __name__=='__main__':
    import sys
    for role in sys.argv[1:] or ['fit','selection']:prepare(role)
