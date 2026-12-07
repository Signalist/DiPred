"""Register by file identity and provenance; only exploration scores select B_ref."""
from pathlib import Path
import hashlib
import json
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT/'research/output_calibration/results'
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def register():
    t = pd.read_csv(OUT/'analysis/trajectory.csv.gz')
    t = t[(t.stage=='full') & (t.band=='all') & t.cohort.isin(
        ['selection','confirm_cylinder','confirm_controlled_cylinder'])]
    means = t.groupby(['cohort','arm']).mse.mean().unstack()
    ranking = means.div(means['map'],axis=0).mean().sort_values()
    assert ranking.index[0]=='prior'
    files = []
    for role in ('fit','expanded','selection','confirm','assessment','final','external'):
        names = sorted(p.name[:-7] for p in (OUT/'scores'/role/'42').glob('*.csv.gz'))
        groups = {}
        for name in names:
            domain = ('controlled_cylinder' if name.startswith('controlled_cylinder-') else
                      'cylinder' if name.startswith('cylinder-') else
                      'airfoil' if role=='external' else 'historical')
            groups.setdefault(domain,[]).append(name)
        for domain, entries in groups.items():
            for i,name in enumerate(sorted(entries,key=lambda n:hashlib.sha256(n.encode()).hexdigest())):
                if role in ('fit','expanded'):
                    stage = 'inner' if i%5==0 else 'train'
                elif role in ('confirm','selection'):
                    stage = 'explore'
                elif role=='external':
                    stage = 'final'
                else:
                    stage = 'confirm' if i%2==0 else 'final'
                files.append(dict(name=name,domain=domain,role=role,stage=stage,
                    receipts={s:sha(OUT/'scores'/role/s/(name+'.csv.gz')) for s in ['42','7','109']}))
    assert len({(r['domain'],r['name']) for r in files})==len(files)
    pinned=['output_calibration/results/freeze.json','output_calibration/results/linear-freeze.json',
            'output_calibration/results/cache-index.csv.gz','identified_state/results/cache-index.csv.gz',
            'horizon_scale/results/fit-cache.json','horizon_scale/results/weights/index.json',
            'feedback_components/results/reference.json','feedback_components/results/freeze.json',
            'memory_age/results/assessment-lock.json','identified_state/results/freeze.json']
    data=dict(parent='4bb438b305ab5739d1a9dc1a87dee46ebbee177b',ranking=ranking.to_dict(),
              dependencies={p:sha(ROOT/'research'/p) for p in pinned},files=files)
    (HERE/'manifest.json').write_text(json.dumps(data,indent=2)+'\n')

if __name__=='__main__':
    register()

