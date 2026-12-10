"""Reserve missing numerical cylinder validation Re before any simulation-source fitting."""
import json
from pathlib import Path
from physical_pairs import catalog
from reserve import digest
from dataset_v5 import ROOT,V4

def run():
    registry=json.loads((ROOT/'reservation.json').read_text())
    used={r['file'] for rows in registry['panels'].values() for r in rows if r['domain']=='numerical_cylinder'}
    used.update(r['file'] for r in json.loads((V4/'paired_reservation.json').read_text())['records'] if r['domain']=='numerical_cylinder')
    candidates=[r for n,r in catalog('cylinder','numerical').items() if n not in used]
    records=sorted(candidates,key=lambda r:digest(('v5-simval-cylinder/'+r['file']).encode()))[:8]
    assert len(records)>=4
    for r in records:r['rates']=[1,2]
    frozen=dict(records=records,reason='Original metadata partition selected no numerical ordinary-cylinder internal validation group because two modulo conditions coincided. Supplement uses only unassigned simulation Re, before any source-mixed checkpoint existed; all original assignments stay fixed.')
    p=ROOT/'sim_validation_supplement.json';s=json.dumps(frozen,indent=2)+'\n'
    if p.exists() and p.read_text()!=s:raise ValueError('drift')
    p.write_text(s);print(len(records),flush=True)

if __name__=='__main__':run()
