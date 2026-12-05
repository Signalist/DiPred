"""Reserve unopened trajectories by metadata, using prior *scored* IDs as exclusions."""
import csv
import hashlib
import io
import json
import os
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa

ROOT=Path(__file__).resolve().parent
ARCH=Path(os.environ.get('PIV_ARCHIVE',ROOT.parents[4]/'OLD/DATASET-5PDE'))
DY=Path(os.environ.get('DIPRED_DY_RESEARCH',ROOT.parents[3]/'DiPred-DY/research'))
OLD=ROOT.parent/'residual_campaign'
DOMAINS=['cylinder','controlled_cylinder','fsi']


def digest(x):
    return hashlib.sha256(x).hexdigest()


def file_ids(node):
    if isinstance(node,list):
        for x in node: yield from file_ids(x)
    if isinstance(node,dict):
        if 'file' in node: yield node.get('group',node.get('domain')),node['file']
        for x in node.values(): yield from file_ids(x)


def main():
    m=json.loads((OLD/'panel.json').read_text())
    used=set(file_ids(m['selected']))
    ids={'campaign_panel':digest((OLD/'panel.json').read_bytes())}
    for path,params in m['exclusion'].items():
        raw=(DY/path).read_bytes(); assert digest(raw)==params['sha256']
        data=json.loads(raw)
        for k in params['keys']:used.update(file_ids(data[k]))
        ids[path]=digest(raw)
    other='333934b'
    path='research/realpde_six_routes_20261117/runs/recoverability_20261118/cross_scene_trajectories.csv'
    raw=subprocess.check_output(['git','show',other+':'+path],cwd=DY.parent)
    ids['other_scene_file_list']=digest(raw)
    for r in csv.DictReader(io.StringIO(raw.decode())):
        used.add((r['scene'],r['file'].split(':')[-1]))
    pools={};panels={'confirm':[],'reserve':[]}
    key=lambda x:digest(('new-transfer-001/'+x).encode())
    for domain in DOMAINS:
        groups=defaultdict(list)
        for path in sorted((ARCH/domain/'hf_dataset/real').glob('*.arrow')):
            with pa.memory_map(str(path)) as f:
                all_names=pa.ipc.open_stream(f).schema.names
            cols=['sim_id','shape_t','shape_h','shape_w','t']
            with pa.memory_map(str(path)) as f:
                reader=pa.ipc.open_stream(f,options=pa.ipc.IpcReadOptions(included_fields=[all_names.index(k) for k in cols]))
                for batchno,batch in enumerate(reader):
                    for i,name in enumerate(batch['sim_id'].to_pylist()):
                        if (domain,name) in used:continue
                        t=np.frombuffer(batch['t'][i].as_buffer(),'<f8')
                        dt=float(np.diff(t).mean())
                        stride=1 if domain=='fsi' else int(round(.02/dt))
                        if stride<1 or len(t[::stride])<440 or not np.allclose(np.diff(t)*stride,dt*stride,atol=2e-5):continue
                        g=name.split('.')[0].split('_')[0]
                        groups[g].append(dict(domain=domain,file=name,shard=path.name,batch=batchno,row=i,
                            dims=[batch[c][i].as_py() for c in cols[1:4]],stride=stride,dt=dt*stride,group=g))
        order=sorted(groups,key=lambda g:key(domain+'/'+g))
        pools[domain]={'files':sum(map(len,groups.values())),'groups':len(groups)}
        for phase,gg in [('confirm',order[::2][:12]),('reserve',order[1::2][:12])]:
            for g in gg:
                pool=sorted(groups[g],key=lambda r:key(domain+'/'+r['file']))
                panels[phase].extend(pool[:min(2 if domain=='controlled_cylinder' else 1,len(pool))])
    for k,v in panels.items():
        assert all(sum(r['domain']==d for r in v)>=3 for d in DOMAINS),(k,pools)
    payload=dict(identities=ids,origins=[0,400],pools=pools,panels=panels,
        selection='Alternating SHA256-sorted Reynolds groups, first twelve groups on each side, up to two actuation settings in controlled cylinder. No velocity or future labels read.',
        use_history='New to these candidate fits. Repository and named scored manifests excluded. Data have been catalogued; global blindness and pretraining exclusion are unverified.',
        time='Cylinder strata dt=.02; FSI stored t advances by one acquisition index. Keep FSI as separate frame-based mechanical/cadence stress test, without asserting physical seconds.')
    target=ROOT/'reservation.json';body=json.dumps(payload,indent=2)+'\n'
    if target.exists() and target.read_text()!=body: raise ValueError('Metadata reservation changed')
    target.write_text(body)
    print(pools,[(k,len(v)) for k,v in panels.items()])


if __name__=='__main__':main()
