"""Metadata-only reservation of all eligible extra cylinder files; no velocity field is opened here."""
import hashlib
import json
import os
from pathlib import Path
import pandas as pd
from .data import HERE,OUT
from physical_pairs import catalog


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    deps=Path(os.environ['DIPRED_BUDGET_RESEARCH'])
    v5=deps/'neural_error_context'
    tr=deps/'transferable_residuals'
    co=v5/'utility_scope/cohorts'
    master=co/'realpde_remaining_files.csv'
    all_rows=pd.read_csv(master)
    candidates=all_rows[(all_rows.domain=='numerical_controlled_cylinder')&(all_rows.status=='adjacent_fit_pool')]
    prior=set()
    docs=[HERE.parent/'autoresearch_error_context/frozen_eval/splits.json',co/'realpde_remaining_reservation.json',
          v5/'reservation.json',*sorted(v5.glob('*_cache.json')),*sorted(tr.glob('*reservation.json'))]
    def collect(obj):
        if isinstance(obj,dict):
            if obj.get('domain')=='numerical_controlled_cylinder' and obj.get('file'):
                prior.add(obj['file'])
            for k,v in obj.items():
                if k not in ('pools','identities','membership','covered_exclusions'):collect(v)
        elif isinstance(obj,list):
            for v in obj:collect(v)
    for path in docs:
        collect(json.loads(path.read_text()))
    available=catalog('controlled_cylinder','numerical')
    records=[]
    for file in sorted(set(candidates.file)-prior):
        r=available[file].copy()
        if abs(r['dt']-.02)>1e-7 or r['dims'][0] <= (19+200-1)*r['stride']:
            continue
        r.update(start=19,re=float(r['group']),aoa=None)
        records.append(r)
    assert records and len({r['file'] for r in records})==len(records)
    lock=dict(files=records,excluded=sorted(prior),manifest_sha256=sha(master),
              sources={str(p.relative_to(deps)) if deps in p.parents else p.name:sha(p) for p in docs},
              weights=json.loads((OUT/'delay-lock.json').read_text()),CL='d121e8fed003eff4642035b2b9f5353d2c5247ca',
              selection='All remaining adjacent_fit_pool numeric controlled-cylinder files with dt=.02 and >=200 frames from start 19. File identity, geometry, cadence and prior metadata only. New forcing files may share Re. Adjacent TransPDE training pool; upstream backbone membership unresolved.',
              question='After cylinder7, evaluate all frozen 20-frame heads and both protocol references. A prior comparator CL-7 episode_plain, B prior comparator refreshed affine_mask, selected using cylinder7 only; CL-7 B also included. Additional confirmatory contrasts physical vs direct and scrambled, full MSE, dynamic and tail. File bootstrap plus equal-Re cluster bootstrap. Distinguish old-baseline improvement from physical-specific benefit.')
    target=HERE/'extra-panel.json'
    if target.exists() and json.loads(target.read_text())!=lock:
        raise RuntimeError('Different prior reservation; preserve original before preparing a separate study')
    target.write_text(json.dumps(lock,indent=2)+'\n')
    print(len(records),'new files',len({r['group'] for r in records}),'Re groups',flush=True)

if __name__=='__main__':
    main()
