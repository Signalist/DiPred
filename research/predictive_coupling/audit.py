"""Verify train/test inventories, published weight digests and full prediction denominators."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from research.physical_state.data import ROLES, read_cases, rows_for
from .fit import HERE, OUT, digest

def provenance():
    lock=json.loads((HERE/'fit-lock.json').read_text())
    lock['results/transition-B.pt']=json.loads((HERE/'transition-protocol.json').read_text())['weights_sha256']
    assert all(digest(HERE/name)==expected for name,expected in lock.items())
    ids, names, sequences, inventory = {}, {}, {}, {}
    duplicate_sequences = set()
    for role in ('fit',*ROLES):
        uv,rows=read_cases(role)
        for v,row in zip(uv,rows):
            name=row['file']
            identity=row.get('full_velocity_sha',name)
            assert ids.setdefault(identity,role)==role and names.setdefault(name,role)==role
            assert hashlib.sha256(v.contiguous().numpy().tobytes()).hexdigest()==row['window_sha']
            frames=v.transpose(0,1).contiguous().numpy()
            hashes=[hashlib.sha256(frame).digest() for frame in frames]
            for i in range(len(frames)-19):
                sig=hashlib.sha256(b''.join(hashes[i:i+20])).digest()
                owner=sequences.setdefault(sig,(role,name))
                if owner[0]!=role:duplicate_sequences.add((owner,(role,name)))
        inventory[role]=dict(files=len({r['file'] for r in rows}),origins=len(rows))
    assert not duplicate_sequences,duplicate_sequences
    (OUT/'split-check.json').write_text(json.dumps(dict(inventory=inventory,weights=len(lock),
        cross_role_shared_files=0,cross_role_shared_20frame_subsequences=0,
        distinct_20frame_hashes=len(sequences)),indent=2)+'\n')

def check_table(role,proto,prefix,arms):
    d=pd.read_csv(OUT/(prefix+'-blocks.csv.gz'))
    q=pd.read_csv(OUT/(prefix+'-frames.csv.gz'))
    expected={(r['file'],r['start']) for r in rows_for(role)}
    assert set(zip(d.file,d.start))==expected
    key=['arm','file','start','block','channel']
    assert len(d)==len(expected)*9*2*arms and d.arm.nunique()==arms
    assert not d.duplicated(key).any() and not q.duplicated(key+['frame']).any()
    assert len(q)==20*len(d) and q.groupby(key).size().eq(20).all()
    assert np.all((q.frame-1)//20+1==q.block)
    assert set(q.frame)==set(range(1,181)) and set(q.channel)=={'u','v'}
    assert set(d.block)==set(range(1,10))
    b=d.set_index(key).sort_index()
    lead=q.groupby(key).mse.mean()
    finite=np.isfinite(b.mse) & np.isfinite(lead)
    assert np.allclose(lead[finite],b.mse[finite],rtol=1e-8,atol=1e-15)
    mask=np.isfinite(d.mse)
    assert np.allclose(d.mse[mask],(d['mean']+d.dynamic)[mask],rtol=1e-8,atol=1e-15)
    assert not d[['mse','mean','dynamic','high_k','high_t','phase_dynamic','boundary','increment']].isna().any().any()
    assert not q.mse.isna().any()
    if proto=='A':
        failures=pd.read_csv(OUT/(prefix+'-failures.csv.gz'))
        failkey=['arm','file','start']
        assert not failures.duplicated(failkey).any()
        start=failures[failkey+['first_unissued_block']]
        for table in (d,q):
            merged=table.merge(start,on=failkey,how='left',validate='many_to_one')
            unavailable=merged.block>=merged.first_unissued_block
            assert np.array_equal(np.isposinf(merged.mse), unavailable)
    return dict(role=role,protocol=proto,table=prefix,arms=arms,files=len({f for f,s in expected}),
        origins=len(expected),frames=len(q),blocks=len(d),flagged=int(d.failed.sum()),
        nonfinite=int((~mask).sum()))

def check_scores():
    audit=[]
    for role in ROLES:
        for proto in 'AB':
            audit.append(check_table(role,proto,f'long-{role}-{proto}',15))
        audit.append(check_table(role,'B','transition-'+role,4))
    pd.DataFrame(audit).to_csv(OUT/'score-audit.csv',index=False)

if __name__=='__main__':
    import sys
    if 'scores' in sys.argv:
        check_scores()
    else:
        provenance()
