"""Metadata-only assignment. Archive reservations may be generated before any scoring."""
import csv
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEPS = Path(os.environ['DIPRED_BUDGET_RESEARCH'])
V5 = DEPS / 'neural_error_context'
CACHE = Path(os.environ['STUDY_CACHE'])
def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()

def read(path):
    return json.loads(Path(path).read_text())

def save(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False)+'\n')

def rank(value):
    return hashlib.sha256(('ec-dec07-v1/'+str(value)).encode()).hexdigest()

def register():
    import numpy as np
    from physical_pairs import catalog
    splits = defaultdict(list)
    state = read(DEPS/'residual_state_20x20/results/cache.json')
    for role, source in [('fit','fit'),('validation','source_selection')]:
        info = state['splits'][source]
        groups = defaultdict(list)
        for i,r in enumerate(info['rows']):
            groups[r['file']].append((r['origin'],i,r))
        for file, entries in sorted(groups.items()):
            entries.sort()
            picks = np.linspace(0,len(entries)-1,min(4,len(entries))).round().astype(int)
            rs = [entries[i] for i in picks]
            splits[role].append(dict(domain='real_foil_source',file=file,group=str(rs[0][2]['re']),
                indices=[i for _,i,_ in rs],origins=[o for o,_,_ in rs],rate=1,
                path='/tmp/dipred-residual-state-20x20/'+source+'.pt',sha256=info['cache'],kind='source'))
    for role, source in [('fit','sim_fit'),('validation','sim_validation')]:
        unique = {(r['domain'],r['file']) for r in read(V5/(source+'_lineage.json'))['files'] if r['unique']}
        for r in read(V5/(source+'_cache.json'))['records']:
            if (r['domain'],r['file']) not in unique: continue
            picks=[0,len(r['origins'])-1]
            splits[role].append(dict(domain=r['domain'],file=r['file'],group=str(r['group']),rate=r['rate'],
                indices=picks,origins=[r['origins'][i] for i in picks],kind='simulation',
                path=str(Path('/tmp/dipred-neural-error-v5')/source/r['cache']),sha256=r['sha256']))
    # Outer split for new heads. Whole Re withheld inside each domain, regardless of cadence.
    val=splits.pop('validation')
    held={d:min({r['group'] for r in val if r['domain']==d},key=rank) for d in {r['domain'] for r in val}}
    for r in val:
        splits['outer' if r['group']==held[r['domain']] else 'validation'].append(r)
    for r in read(DEPS/'transferable_residuals/paired_cache.json')['records']:
        splits['old_panel'].append(dict(domain=r['domain'],file=r['file'],group=str(r['group']),rate=1,
           indices=list(range(len(r['origins']))),origins=r['origins'],kind='simulation',
           path=str(Path('/tmp/dipred-transferable-residuals/paired')/r['cache']),sha256=r['sha256']))
    cohort=V5/'utility_scope/cohorts'
    excluded={(r['domain'],r['file']) for rows in read(cohort/'realpde_remaining_reservation.json')['panels'].values() for r in rows}
    prior={(r['domain'],r['file']) for recs in splits.values() for r in recs}
    for group in read(V5/'reservation.json')['panels'].values():
        prior.update((r['domain'],r['file']) for r in group)
    remain=defaultdict(list)
    for r in csv.DictReader((cohort/'realpde_remaining_files.csv').open()):
        key=(r['domain'],r['file'])
        if r['status']=='adjacent_fit_pool' and key not in excluded|prior:
            remain[r['domain']].append(r)
    for dom, seq in sorted(remain.items()):
        geometry=seq[0]['geometry']
        source=catalog(geometry,'numerical')
        used=set()
        for rec in sorted(seq,key=lambda a:rank((dom,a['file']))):
            if rec['group'] in used or len(used)>=8:continue
            r=source[rec['file']].copy()
            used.add(rec['group'])
            for rate in (1,2):
                a=r.copy()
                n=(r['dims'][0]-1)//r['stride']+1
                # Equal last observed frame, disjoint early and late windows.
                last=((n-41)//2)*2
                if last-38<80:continue
                a.update(rate=rate,kind='archive',origins=[t//rate-19 for t in (38,last)],prior_status=rec['status'])
                a['dt']*=rate
                a['stride']*=rate
                splits['fresh'].append(a)
    save(ROOT/'frozen_eval/splits.json',dict(splits))
    print({k:len({(r['domain'],r['file']) for r in a}) for k,a in splits.items()})
if __name__=='__main__':
    register()
