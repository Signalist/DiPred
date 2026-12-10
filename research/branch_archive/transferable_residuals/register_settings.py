"""Metadata-only prospective setting/trajectory reservation within previously encountered Reynolds groups."""
import csv
import io
import json
import subprocess
from collections import defaultdict
import numpy as np
import pyarrow as pa
from reserve import ROOT,ARCH,DY,OLD,digest,file_ids
from foil_panel import canonical


def build():
    registry=json.loads((ROOT/'reservation.json').read_text());foil=json.loads((ROOT/'foil_reservation.json').read_text())
    used={(r['domain'],r['file']) for v in registry['panels'].values() for r in v}
    used.update(('foil',r['file']) for r in foil['records'])
    p=json.loads((OLD/'panel.json').read_text());used.update((r['domain'],r['file']) for r in p['selected'])
    for name,params in p['exclusion'].items():
        raw=(DY/name).read_bytes();assert digest(raw)==params['sha256'];d=json.loads(raw)
        for key in params['keys']:used.update(file_ids(d[key]))
    path='research/realpde_six_routes_20261117/runs/recoverability_20261118/cross_scene_trajectories.csv'
    buf=subprocess.check_output(['git','show','333934b:'+path],cwd=DY.parent)
    for r in csv.DictReader(io.StringIO(buf.decode())):used.add((r['scene'],r['file'].split(':')[-1]))
    from flow import RAW
    knownfoil={canonical(p.name) for p in RAW.glob('*.h5')}
    files=[]
    for d in ['controlled_cylinder','fsi','foil']:
        bucket=defaultdict(list)
        for shard in sorted((ARCH/d/'hf_dataset/real').glob('*.arrow')):
            with pa.memory_map(str(shard)) as m:
                reader=pa.ipc.open_stream(m,options=pa.ipc.IpcReadOptions(included_fields=[0,3,4,5,13]))
                for ib,b in enumerate(reader):
                    for row,fn in enumerate(b['sim_id'].to_pylist()):
                        if (d,fn) in used or (d=='foil' and canonical(fn) in knownfoil):continue
                        re=fn.split('_')[0];t=np.frombuffer(b['t'][row].as_buffer(),'<f8');dt=float(np.diff(t).mean())
                        stride=1 if d=='fsi' else max(1,round(.02/dt));dt*=stride
                        if len(t[::stride])<80:continue
                        bucket[re].append(dict(domain=d,file=fn,shard=shard.name,group=re,batch=ib,row=row,stride=stride,dt=dt,
                            dims=[b[k][row].as_py() for k in ['shape_t','shape_h','shape_w']],origins=[0,(len(t[::stride])-40)//2]))
        for files_in_group in bucket.values():
            files_in_group.sort(key=lambda r:digest(('within-condition-wave-1/'+d+'/'+r['file']).encode()))
            files.extend(files_in_group[:1])
    assert all(sum(r['domain']==key for r in files)>=3 for key in ['controlled_cylinder','fsi','foil'])
    target=ROOT/'settings_reservation.json';body=json.dumps(dict(records=files,parent_panels=['reservation.json','foil_reservation.json'],phase='Distinct original file and setting or acquisition repeat within familiar geometries/previously scored Reynolds groups. Not a new-Re claim. Rule one SHA-ranked unused file in each available Re. Excludes every previous panel file and the named historical ledgers. No fields opened before freezing.'),indent=2)+'\n'
    if target.exists() and body!=target.read_text():raise ValueError('Setting identities changed')
    target.write_text(body);print({key:sum(r['domain']==key for r in files) for key in ['controlled_cylinder','fsi','foil']},flush=True)


if __name__=='__main__':build()
