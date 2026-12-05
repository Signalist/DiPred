"""Score-independent trajectory fingerprint audit for the ten issued convection members."""
import hashlib
import json
from collections import Counter, defaultdict
from itertools import combinations

import h5py
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from rb_panel import ARCH, CACHE, HERE, REG, verified
from panel_data import ROOT, WELL, LOCAL, file_hash
from lineage import base_index, frameids
from dataset_v5 import pathset


def sha(frame):
    return hashlib.sha256(np.ascontiguousarray(frame).tobytes()).hexdigest()


def projected(root, rec, factor):
    with h5py.File(root / 'data/test' / rec['file']) as h:
        v = h['t1_fields/velocity']
        for start in range(0, 200, 10):
            slab = torch.from_numpy(v[rec['member'], start:start+10])
            yield F.avg_pool2d(slab.permute(0, 3, 2, 1).contiguous().float(), factor).numpy()


def run():
    lock = verified()
    issued = json.loads((HERE / 'cache.json').read_text())
    assert issued['lock'] == lock
    rows = json.loads(REG.read_text())['records']
    cases, within, summaries = {}, [], []
    assert len(rows) == len(issued['records']) == 10
    for i, (r, receipt) in enumerate(zip(rows, issued['records'])):
        identity = CACHE / f'{i:03}.identity.json'
        assert file_hash(identity) == receipt['full_identity']
        ident = json.loads(identity.read_text())
        assert (ident['file'], ident['member']) == (r['file'], r['member'])
        uv = np.concatenate(list(projected(ARCH, r, (4, 8))))
        assert len(uv) == 200 and sha(uv) == ident['pooled_full']
        assert [sha(f) for f in uv] == ident['pooled_hashes']
        key = r['row_key']
        cases[key] = (ident, uv)
        summaries.append(dict(order=i, file=r['file'], member=r['member'], rayleigh=r['rayleigh'], prandtl=r['prandtl'], full_raw_sha=ident['raw_full'], full_pooled_sha=ident['pooled_full'], distinct_raw=len(set(ident['raw_hashes'])), distinct_pooled=len(set(ident['pooled_hashes']))))
    repeated = set()
    for (a, (fa, va)), (b, (fb, vb)) in combinations(cases.items(), 2):
        eq = set(fa['pooled_hashes']).intersection(fb['pooled_hashes'])
        raw = set(fa['raw_hashes']).intersection(fb['raw_hashes'])
        item = dict(earlier=a, later=b, equal_raw=len(raw), equal_pooled=len(eq), equal_indices=json.dumps([i for i,(p,q) in enumerate(zip(fa['pooled_hashes'],fb['pooled_hashes'])) if p==q]))
        for stage, sl in [('early',slice(0,40)), ('late',slice(160,200)), ('full',slice(None))]:
            x, y = va[sl].astype(np.float64), vb[sl].astype(np.float64)
            den = (np.mean(x*x) + np.mean(y*y)) / 2
            item['relative_rms_'+stage] = np.sqrt(np.mean((x-y)**2)/den)
        within.append(item)
        if len(eq) >= 5:
            repeated.add(b)
    by_frame = defaultdict(set)
    for key,(dig,_) in cases.items():
        for h in set(dig['pooled_hashes']):
            by_frame[bytes.fromhex(h)].add(key)
    overlaps = Counter()
    prior_counts = defaultdict(set)
    def check(old_key, frames):
        for h in set(frames):
            prior_counts[old_key[0]].add(h)
            for k in by_frame.get(h, ()):
                overlaps[(k, *old_key)] += 1
    print('Index the original study and subsequent development windows', flush=True)
    for h, metadata in base_index().items():
        for old_key in metadata:
            check(old_key, [h])
    for phase in ('sim_fit', 'sim_validation', 'confirmation', 'replication'):
        for path, r, _ in pathset(phase):
            assert file_hash(path)==r['sha256']
            rec=torch.load(path, map_location='cpu')
            check(('v5/'+phase,r['domain'],r['file']),set().union(*(frameids(x,y) for x,y in zip(rec['x'],rec['y']))))
    shear=json.loads((ROOT/'well_reservation.json').read_text())['panels']
    for phase in ('confirmation','replication'):
        for r in shear[phase]:
            frames=(bytes.fromhex(sha(f)) for slab in projected(WELL, r, (16,4)) for f in slab)
            check(('shear/'+phase,'numerical_shear_flow',r['file']+'#'+str(r['member'])),frames)
    s=torch.load(LOCAL/'seoul'/'issued.pt',map_location='cpu')
    check(('seoul','real_seoul_cylinder','D2Q1.mat'),set().union(*(frameids(x,y) for x,y in zip(s['x'],s['y']))))
    compare=[]
    for (k,phase,domain,fp),n in sorted(overlaps.items()):
        compare.append(dict(member=k,old_phase=phase,old_domain=domain,old_file=fp,shared_distinct_projected=n))
        if n>=5:repeated.add(k)
    for s,r in zip(summaries,rows):
        s['registered']=True
        s['content_unique']=r['row_key'] not in repeated
    pd.DataFrame(summaries).to_csv(HERE/'cohort_files.csv',index=False)
    pd.DataFrame(within).to_csv(HERE/'pair_distances.csv',index=False)
    pd.DataFrame(compare,columns=['member','old_phase','old_domain','old_file','shared_distinct_projected']).to_csv(HERE/'old_matches.csv',index=False)
    out=dict(model_binding=lock,originals_registered=len(rows),unique_after_rule=len(rows)-len(repeated),whole_frames_checked=200*len(rows),complete_pair_distances=len(within),max_pair_shared_distinct_projected=max(r['equal_pooled'] for r in within),max_shared_older_file=max(overlaps.values(),default=0),min_pair_relative_rms_full=min(r['relative_rms_full'] for r in within),other_phase_distinct_frames={k:len(v) for k,v in prior_counts.items()},distinct_prior_frames=len(set().union(*prior_counts.values())),rule='At least five distinct equal two-component complete projected velocity fields shared with an earlier file; give priority to parent registration order. Distances over all times reported descriptively, independently of scores.',unopened_test_files=25,unopened_other_members_per_selected=4)
    (HERE/'content.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2),flush=True)

if __name__=='__main__':run()
