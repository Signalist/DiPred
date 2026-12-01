"""Trace original velocity identities, processed caches and certified roles independently."""
import csv
import hashlib
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pyarrow as pa
from long_piv.io_data import REAL
from flow import RAW, records
from complement.data import OUT as PRIOR
from .engines import ROOT

OUT=ROOT/'results'


def sha_file(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()


def run():
    forecast=ROOT.parents[1]/'Forecast/Runtime/runs/five_pde_reliability_20261114/splits.json'
    splits=json.loads(forecast.read_text())['scenarios']
    manifest=json.loads((REAL/'download_manifest.json').read_text())
    shards={f['rfilename']:f.get('lfs',{}).get('sha256','') for f in manifest['files']}
    current=json.loads((PRIOR/'ledger.json').read_text());usage=json.loads((PRIOR/'research_usage.json').read_text())
    projected={}
    for file in PRIOR.glob('data_*.json'):
        for r in json.loads(file.read_text()):
            if isinstance(r,dict) and 'sha256' in r:projected[r['domain'],r['kind'],r['file']]=r['sha256']
    window={(r['domain'],r['kind'],r['file']):r['panels'] for r in usage['files']}
    with (PRIOR/'prior_workspace_usage.csv').open() as f:old=list(csv.DictReader(f))
    base={(r['domain'],r['kind'],r['file']):r for r in old}
    groups=defaultdict(list)
    for k in base:
        d,kind,name=k
        if kind=='real':
            hit=next(r for r in splits[d] if r['id']==name)
        else:
            idx=json.loads((ROOT.parent/'.cache/complement'/f'index-{d}-{kind}.json').read_text());hit=idx[name]
        path=d+'/hf_dataset/'+kind+'/'+Path(hit['shard']).name
        groups[path].append((hit['batch'],hit['row'],k))
    def compute(item):
        path,members=item;by=defaultdict(list)
        for batch,row,k in members:by[batch].append((row,k))
        rows=[]
        with pa.memory_map(str(REAL/path)) as f:
            for b,batch in enumerate(pa.ipc.open_stream(f)):
                for i,k in by[b]:
                    d,kind,name=k
                    if batch['sim_id'][i].as_py()!=name:raise ValueError(k)
                    h=hashlib.sha256()
                    for c in ('t','u','v'):
                        h.update(memoryview(batch[c][i].as_buffer()).cast('B'))
                    shape=[int(batch[c][i].as_py()) for c in ('shape_t','shape_h','shape_w')]
                    times=np.frombuffer(batch['t'][i].as_buffer(),'<f8')
                    r=base[k];roles=r['roles'].split('|');hist=window.get(k,[])
                    if 'forced_fit' in roles:use='source: reference/small and full FNO/linear fit; six FNO and thirteen linear prefixes'
                    elif 'forced_dev' in roles:use='source: selection, paired interventions and latency'
                    elif 'forced_test' in roles:use='historical Re-held-out assessment; additional diagnostics'
                    elif 'station_dev' in roles:use='historical source development; supplementary paired perturbation'
                    else:use='prior use/inventory; see original and adjacent roles'
                    rows.append(dict(domain=d,kind=kind,file=name,condition=r['re'],payload_sha256=h.hexdigest(),
                        object=path,object_sha256=shards[path],batch=b,row=i,shape='x'.join(map(str,shape)),time_range=f'{times[0]}..{times[-1]}',
                        dt=float(np.median(np.diff(times))),processed_sha256=projected.get(k,''),
                        preprocessing=('32x64 area pooling' if projected.get(k) else 'see prior role; Forecast uses 32x64 stride'),
                        normalization='FNO per input RMS; analog source per-file training scale and query prefix RMS' if 'forced_' in r['roles'] else 'as in original role-specific manifest',
                        backbone_train=('forced FNO' if 'forced_fit' in roles else '')+(' original static FNO' if r['original_stationary_backbone_train']=='True' else ''),
                        reference_fit='forced analog' if 'forced_fit' in roles else ('static phase' if 'station_fit' in roles else ''),
                        prior_roles=r['roles']+' '+r['corrector_prior'],forecast_role=r['forecast_split'],prior_risk_windows=r['risk_training_windows'],
                        transfer_scored=r['recoverability_transfer'],scored_windows=json.dumps(hist,separators=(',',':')),current_role=use))
        return rows
    rows=[]
    with ThreadPoolExecutor(3) as pool:
        for group in pool.map(compute,groups.items()):rows.extend(group)
    naca={r['file']:(r,role) for role in ('train','development') for r in records(role)}
    for p in sorted(RAW.glob('*.h5')):
        lab=naca.get(p.name);r,role=lab if lab else ({},'original protocol separate historical records')
        rows.append(dict(domain='original_NACA4418',kind='real',file=p.name,condition=r.get('re',p.stem.split('_')[0]),
                         payload_sha256=sha_file(p),object='competition/train_real/'+p.name,shape=r.get('frames',''),
                         prior_roles=role,backbone_train='original NACA model' if role=='train' else '',current_role='historical cross-backbone evidence only'))
    shang=ROOT.parent/'.cache/long-piv/cylinder_vel.mat'
    if shang.is_file():rows.append(dict(domain='Shang',kind='real',file=shang.name,condition='Re413',payload_sha256=sha_file(shang),
                                        object='10.5281/zenodo.20765567',prior_roles='historical confirmation',current_role='history only'))
    for r in json.loads((OUT/'catalog.json').read_text())['files']:
        row=dict(domain='VIV',kind='real',file=r['file'],condition=r['case'],object='10.57745/HPA87O file '+str(r['file_id']),
                 object_publisher_md5=r['md5'],shape='1000x201x416x2',dt=.1,time_range='1000 samples; absolute timestamps per archive',
                 preprocessing='physical u/v by archive decoding, x/D [1,8], y/D [-2,2], masked area pooling',
                 normalization='original m/s; pretrained expert-specific prefix normalization',scored_windows='origin 0,20 observed+980 forecast',
                 prior_roles='historic five-case confirmation' if r['role']=='historical' else 'same-facility condition replication',
                 current_role='historical diagnosis' if r['role']=='historical' else 'prospective sealed condition')
        cache=ROOT.parent/'.cache'/('complement/independent-viv' if r['role']=='historical' else 'wake-audit/sealed')
        file=cache/(r['case']+'.npz')
        if file.is_file():row['payload_sha256']=sha_file(file)
        rows.append(row)
    columns=sorted({k for row in rows for k in row})
    with (OUT/'record_identity.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,columns,lineterminator="\n");w.writeheader();w.writerows(sorted(rows,key=lambda r:(r['domain'],r['kind'],r['file'])))
    print(len(rows),'identities',len(groups),'source shards',flush=True)

if __name__=='__main__':run()
