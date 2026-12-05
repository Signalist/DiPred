"""Lock the official real-foil record IDs from metadata without reading either velocity field."""
import csv
import io
import json
import subprocess
from pathlib import Path
from collections import defaultdict
import numpy as np
import pyarrow as pa

from reserve import ARCH,ROOT,DY,OLD,digest,file_ids


def canonical(value):
    a,b=value.removesuffix('.h5').split('_') if hasattr(value,'removesuffix') else value[:-3].split('_')
    return (int(a),float(b))


def build():
    old=json.loads((OLD/'panel.json').read_text());used=set();ids={}
    for name,spec in old['exclusion'].items():
        raw=(DY/name).read_bytes();assert digest(raw)==spec['sha256'];ids[name]=digest(raw)
        data=json.loads(raw)
        for k in spec['keys']:
            for group,fn in file_ids(data[k]):
                if group=='foil':used.add(canonical(fn))
    loc='research/realpde_six_routes_20261117/runs/recoverability_20261118/cross_scene_trajectories.csv'
    content=subprocess.check_output(['git','show','333934b:'+loc],cwd=DY.parent)
    for r in csv.DictReader(io.StringIO(content.decode())):
        if r['scene']=='foil':used.add(canonical(r['file'].split(':')[-1]))
    ids[loc]=digest(content)
    from flow import RAW
    for p in RAW.glob('*.h5'):
        try:used.add(canonical(p.name))
        except ValueError:pass
    official={}
    for role in ['out_dist','in_dist','remain']:
        name=(role+'_test_params_real.json') if role!='remain' else 'remain_params_real.json'
        p=ARCH/'foil'/name;ids[name]=digest(p.read_bytes())
        for k in json.loads(p.read_text()):official[k]=role
    remain=defaultdict(list)
    for f in official:
        if canonical(f) not in used:remain[canonical(f)[0]].append(f)
    # Each eligible Re gets a single trajectory, prioritising official held files and stable SHA within each stratum.
    order=lambda fn:(['out_dist','in_dist','remain'].index(official[fn]),digest(('field-law-foil-2/'+fn).encode()))
    selection={min(fns,key=order) for fns in remain.values()}
    records=[]
    for f in sorted((ARCH/'foil/hf_dataset/real').glob('*.arrow')):
        with pa.memory_map(str(f)) as m:
            rr=pa.ipc.open_stream(m,options=pa.ipc.IpcReadOptions(included_fields=[0,3,4,5,13]))
            for j,b in enumerate(rr):
                for i,fn in enumerate(b['sim_id'].to_pylist()):
                    if fn not in selection:continue
                    t=np.frombuffer(b['t'][i].as_buffer(),'<f8');step=float(np.diff(t).mean())
                    stride=max(1,round(.02/step));dt=step*stride
                    assert np.allclose(np.diff(t)*stride,dt,atol=2e-5)
                    # Preserve every eligible group; forecast starts predeclared at 0 and the middle of the usable series.
                    dims=[b[c][i].as_py() for c in ['shape_t','shape_h','shape_w']]
                    records.append(dict(domain='foil',file=fn,group=str(canonical(fn)[0]),official=official[fn],shard=f.name,batch=j,row=i,dims=dims,stride=stride,dt=dt,origins=[0,(len(t[::stride])-40)//2]))
    assert {r['file'] for r in records}==selection and len(records)>=4
    target=ROOT/'foil_reservation.json';body=json.dumps(dict(identities=ids,records=records,covered_exclusions=len(used),membership='Official archive, exact/canonical filename exclusions across named prior corrector registries and accessible competition train_real files; acquisition-level equivalence and backbone membership unverifiable.'),indent=2)+'\n'
    if target.exists() and target.read_text()!=body:raise ValueError('Foil metadata identity drift')
    target.write_text(body);print(len(records),len(remain),flush=True)


if __name__=='__main__':build()
