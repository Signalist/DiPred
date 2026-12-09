"""Verify physical identities and inter-role duplicate windows, including all extra cylinders."""
import hashlib
import json
import subprocess
import time
import pandas as pd
import torch
from .core import Endpoints, OUT, ROOT, ROLES, cases, dump, reference_tape, sha
from .cl_tape import PIN

def run():
    records=[];names={};identities={};sequences={}
    lineage=pd.read_csv(ROOT/'research/ordered_feedback/results/lineage.csv')
    for role in ('fit',*ROLES):
        seq,rows=cases(role)
        for v,r in zip(seq,rows):
            name=r['file'];sig=r.get('window_sha',r['sha256'] if 'sha256' in r else '')
            assert hashlib.sha256(v.contiguous().numpy().tobytes()).hexdigest()==sig
            identity=r.get('full_velocity_sha',name)
            assert names.setdefault(name,role)==role and identities.setdefault(identity,role)==role
            frames=[hashlib.sha256(f).digest() for f in v.transpose(0,1).contiguous().numpy()]
            for k in range(len(frames)-19):
                digest=hashlib.sha256(b''.join(frames[k:k+20])).digest()
                assert sequences.setdefault(digest,role)==role
            l=lineage[(lineage.role==role)&(lineage.file==name)]
            records.append(dict(role=role,file=name,start=r['start'],window_sha=sig,
                full_velocity_sha=r.get('full_velocity_sha',''),shard=r.get('shard',''),
                upstream_manifest=l.backbone_manifest.iloc[0] if len(l) else 'adjacent train pool; global backbone exposure unknown',
                group=r['group'],exposure='previously inspected' if role!='fit' else 'new head training'))
    table=pd.DataFrame(records);table.to_csv(OUT/'origins.csv',index=False)
    locks=['research/ordered_feedback/source-lock.json','research/ordered_feedback/results/lineage.csv',
           'research/ordered_feedback/results/cylinder-identities.json','research/physical_state/results/extra-identities.json',
           'research/physical_state/extra-panel.json','research/physical_state/results/delay-lock.json',
           'research/physical_state/results/common-only-weights-A.json','research/physical_state/results/common-only-weights-B.json',
           'research/predictive_coupling/fit-lock.json','research/closed_loop_training/results/parity.json']
    dump(OUT/'source-lock.json',dict(parent='4764c1b8615c250cf52ba20dbe5035aad757925b',CL=PIN,
        artifacts={p:sha(ROOT/p) for p in locks},panels=table.groupby('role').agg(files=('file','nunique'),origins=('start','size')).T.to_dict(),
        cross_role_file_or_20frame_matches=0,distinct_20frame_hashes=len(sequences),origin_sha=sha(OUT/'origins.csv')))
    ep=Endpoints()
    seq,_=cases('fit')
    torch.cuda.synchronize();t=time.monotonic();torch.cuda.reset_peak_memory_stats()
    pair=reference_tape(ep,seq,'corr')
    torch.cuda.synchronize()
    dump(OUT/'cache-cost.json',dict(anchor='corr',files=len(seq),native_sample_calls=ep.calls,seconds=time.monotonic()-t,
        peak_MiB=torch.cuda.max_memory_allocated()/2**20,field_bytes=pair.numel()*pair.element_size(),
        note='One cold construction, including device-to-host copies, excluding disk write and file loading. Only offline consumes this cache.'))
if __name__=='__main__':run()
