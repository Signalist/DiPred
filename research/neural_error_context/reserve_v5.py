"""Deterministic metadata-only assignment. No velocities read during reservation."""
import csv
import io
import json
import subprocess
from collections import defaultdict,Counter
from pathlib import Path
from physical_pairs import catalog
from reserve import ROOT as V4, ARCH, OLD, DY, digest, file_ids
from foil_panel import canonical
from flow import RAW

ROOT=Path(__file__).resolve().parent
def main():
    blocked=set()
    for ph in ('confirm','reserve','foil','settings','paired'):
        for r in json.loads((V4/f'{ph}_cache.json').read_text())['records']:
            mode,geo=(r['domain'].split('_',1) if ph=='paired' else ('real',r['domain']))
            blocked.add((mode,geo,r['file']))
    p=json.loads((OLD/'panel.json').read_text())
    blocked.update(('real',r['domain'],r['file']) for r in p['selected'])
    for fname,a in p['exclusion'].items():
        raw=(DY/fname).read_bytes();assert digest(raw)==a['sha256']
        for k in a['keys']:blocked.update(('real',g,f) for g,f in file_ids(json.loads(raw)[k]))
    buf=subprocess.check_output(['git','show','333934b:research/realpde_six_routes_20261117/runs/recoverability_20261118/cross_scene_trajectories.csv'],cwd=DY.parent)
    for r in csv.DictReader(io.StringIO(buf.decode())):blocked.add(('real',r['scene'],r['file'].split(':')[-1]))
    knownfoil={canonical(f.name) for f in RAW.glob('*.h5')}
    panels=defaultdict(list);available={}
    order=lambda key:digest(('v5-partition-physical-fields/'+key).encode())
    for geo in ('controlled_cylinder','cylinder','fsi','foil'):
        rr=catalog(geo,'real');ss=catalog(geo,'numerical')
        real={n:r for n,r in rr.items() if ('real',geo,n) not in blocked and (geo!='foil' or canonical(n) not in knownfoil)}
        sim={n:r for n,r in ss.items() if ('numerical',geo,n) not in blocked}
        available[geo]=dict(real=len(real),numerical=len(sim))
        # First two unseen real settings per nominal group, matched simulation kept out of source.
        by=defaultdict(list)
        for n,r in real.items():by[r['group']].append(n)
        reserved=set()
        for group,g in sorted(by.items(),key=lambda x:order(geo+x[0]))[:15]:
            for ix,n in enumerate(sorted(g,key=lambda v:order(geo+v))[:2]):
                ph=('confirmation','replication')[ix];panels[ph].append(real[n])
                if n in sim:panels[ph].append(sim[n]);reserved.add(n)
        rest=defaultdict(list)
        for n,r in sim.items():
            if n not in reserved:rest[r['group']].append(n)
        for j,(group,seq) in enumerate(sorted(rest.items(),key=lambda x:order('numeric/'+geo+x[0]))):
            ranked=sorted(seq,key=lambda v:order('extra/'+geo+v))
            # Separate source-validation Re from source-fit Re; an extra mixed-modality holdout is by setting.
            if geo=='cylinder' and j%4==0:panels['confirmation' if j%8==0 else 'replication'].append(sim[ranked[0]]);continue
            part='sim_validation' if j%4==0 else 'sim_fit'
            if part=='sim_fit' and sum(r['geometry']==geo for r in panels[part])>=48:continue
            if part=='sim_validation' and sum(r['geometry']==geo for r in panels[part])>=15:continue
            for n in ranked[:(4 if part=='sim_fit' else 2)]:panels[part].append(sim[n])
    ids=[(r['modality'],r['geometry'],r['file']) for g in panels.values() for r in g]
    assert len(ids)==len(set(ids))
    for k in ('sim_fit','sim_validation'):assert all(r['modality']=='numerical' for r in panels[k])
    for k,records in panels.items():
        for r in records:
            r['rates']=[1,2] if min(r['dims'][0]//r['stride'],10000)>=80 else [1]
    payload=dict(available_before_partition=available,panels=panels,scope='Additional simulations are a separately labeled supervised source; zero target measurement labels. No external outcome used in assignment. Existing development five panels permanently used. Content and original-file overlaps audited before interpreting results. Calibration vs fit separated by Re within numerical source; confirmation is new setting, not necessarily unseen Re. Nominal plus twice sample interval for within-file tests, identical original file assigned to one role only.')
    body=json.dumps(payload,indent=2)+'\n';path=ROOT/'reservation.json'
    if path.exists() and path.read_text()!=body:raise ValueError('reservation drift')
    path.write_text(body)
    print(available,{k:dict(Counter(r['domain'] for r in a)) for k,a in panels.items()},flush=True)

if __name__=='__main__':main()
