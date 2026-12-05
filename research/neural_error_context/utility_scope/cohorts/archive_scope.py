"""Separate protocol-new RealPDE names, prior-corrector exposure, and adjacent-model exposure."""
import ast,collections,json
import pandas as pd
from history_join import history
from reserve_panel import ROOT,H,canon
def main():
    idx,_=history();d=pd.read_csv(ROOT/'catalog.csv');records=[];rows=[]
    for a in d.to_dict('records'):
        if not a['qualified']:continue
        m,g=a['domain'].split('_',1);k=canon(a['file']);z=idx[m,g,k];c=z.get('corrector_score',[])+z.get('corrector_fit',[])
        cls='old_corrector' if c else 'other_evaluation' if z.get('other_scored') else 'adjacent_fit_pool' if z.get('other_train_pool') or z.get('risk_training') else 'undocumented'
        rec=dict(domain=a['domain'],modality=m,geometry=g,file=a['file'],group=str(a['group']),old_corrector=' | '.join(c),other_evaluation=' | '.join(z.get('other_scored',[])),other_training=' | '.join(z.get('other_train_pool',[])),status=cls)
        rows.append(rec)
        if m=='numerical' and not c:
            n=a['available_frames'];records.append(dict(**rec,dt=float(a['dt']),dims=ast.literal_eval(a['dims']),origins=[0,n-40] if n>=80 else [0],previous_nominal_Re=bool(a['previous_group'])))
    summary=pd.DataFrame(rows);summary.to_csv(ROOT/'realpde_remaining_files.csv',index=False)
    panels={'extension_a':[],'extension_b':[]};rank=lambda s:H(('dipred-remaining/archive-conditioned/v1/'+s).encode())
    for geo in sorted({r['geometry'] for r in records}):
        groups=collections.defaultdict(list)
        for r in records:
            if r['geometry']==geo:groups[r['group']].append(r)
        for j,g in enumerate(sorted(groups,key=lambda x:rank(geo+x))):
            rr=sorted(groups[g],key=lambda r:rank(geo+r['file']))[0];panels[('extension_a','extension_b')[j%2]].append(rr)
    out=dict(panels=panels,scope='Optional extra transfer on previously unused Corrector file IDs after conservative registry exclusions; every numerical object belongs to a prior adjacent TransPDE optimization pool. Not an independent facility or blind project replication. Two disjoint original-file panels and disjoint Re within each geometry. Registered and not opened.',counts=summary.groupby(['domain','status']).size().rename('files').reset_index().to_dict('records'),typed_catalog_sha=H((ROOT/'catalog.csv').read_bytes()),earlier_score_hash=H((ROOT/'history_sources.json').read_bytes()))
    (ROOT/'realpde_remaining_reservation.json').write_text(json.dumps(out,indent=2)+'\n');print(summary.groupby(['domain','status']).size().to_string());print({k:len(a) for k,a in panels.items()})
if __name__=='__main__':main()
