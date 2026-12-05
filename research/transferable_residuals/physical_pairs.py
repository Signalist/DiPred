"""Metadata-only paired measurement/simulation route; preserve distinct modality identities."""
import csv
import io
import json
import subprocess
from collections import defaultdict
import numpy as np
import pyarrow as pa
from reserve import ROOT,ARCH,DY,OLD,digest,file_ids
from foil_panel import canonical


def catalog(dom,mode):
    out={}
    for f in sorted((ARCH/dom/'hf_dataset'/mode).glob('*.arrow')):
        with pa.memory_map(str(f)) as m:
            reader=pa.ipc.open_stream(m,options=pa.ipc.IpcReadOptions(included_fields=[0,3,4,5,13]))
            for j,b in enumerate(reader):
                for i,fn in enumerate(b['sim_id'].to_pylist()):
                    t=np.frombuffer(b['t'][i].as_buffer(),'<f8');step=float(np.diff(t).mean())
                    st=1 if dom=='fsi' else max(1,round(.02/step));dt=st*step
                    if len(t[::st])<80 or not np.allclose(st*np.diff(t),dt,atol=2e-5):continue
                    out[fn]=dict(domain=mode+'_'+dom,geometry=dom,modality=mode,file=fn,group=fn.split('.')[0].split('_')[0],
                       shard=f.name,batch=j,row=i,dims=[b[k][i].as_py() for k in ['shape_t','shape_h','shape_w']],stride=st,dt=dt,
                       origins=[0,(len(t[::st])-40)//2])
    return out


def main():
    used=set()
    for key in ['foil_reservation.json','settings_reservation.json']:
        used.update((r['domain'],r['file']) for r in json.loads((ROOT/key).read_text())['records'])
    for v in json.loads((ROOT/'reservation.json').read_text())['panels'].values():used.update((r['domain'],r['file']) for r in v)
    prev=json.loads((OLD/'panel.json').read_text());used.update((r['domain'],r['file']) for r in prev['selected'])
    for name,params in prev['exclusion'].items():
        raw=(DY/name).read_bytes();assert digest(raw)==params['sha256'];data=json.loads(raw)
        for k in params['keys']:used.update(file_ids(data[k]))
    path='research/realpde_six_routes_20261117/runs/recoverability_20261118/cross_scene_trajectories.csv'
    src=subprocess.check_output(['git','show','333934b:'+path],cwd=DY.parent)
    for row in csv.DictReader(io.StringIO(src.decode())):used.add((row['scene'],row['file'].split(':')[-1]))
    from flow import RAW
    foil={canonical(p.name) for p in RAW.glob('*.h5')}
    result=[]
    for dom in ['cylinder','controlled_cylinder','fsi','foil']:
        sim=catalog(dom,'numerical');groups=defaultdict(list)
        if dom=='cylinder':
            for fn,r in sim.items():groups[r['group']].append(fn)
        else:
            real=catalog(dom,'real')
            for fn in sorted(set(sim)&set(real)):
                if (dom,fn) in used or (dom=='foil' and canonical(fn) in foil):continue
                groups[real[fn]['group']].append(fn)
        order=lambda txt:digest(('sim-real-pair-1/'+dom+'/'+txt).encode())
        for g in sorted(groups,key=order)[:10]:
            pick=min(groups[g],key=order);result.append(sim[pick])
            if dom!='cylinder':result.append(real[pick])
    assert len(result)>=30
    record=dict(records=result,scope='New measured IDs excluded from previously named and scored manifests. Simulation and experiment share nominal parameters, not a time-resolved ground-truth pair. Origins are 0/midpoint of each independent trajectory. Numerical cases have unknown upstream training membership. FSI step is an acquisition index for each modality. Ordinary cylinder is numerical-only in this final transfer; all eligible measured records had already been scored.',selection='Up to ten SHA-ranked groups, one as-yet unused measured/simulation filename pair per group, fixed before either field. Distinct sites from previous settings under familiar parameters; no new geometry claim.')
    f=ROOT/'paired_reservation.json';body=json.dumps(record,indent=2)+'\n'
    if f.exists() and f.read_text()!=body:raise ValueError('changed metadata identities')
    f.write_text(body);print({k:sum(r['domain']==k for r in result) for k in sorted(set(r['domain'] for r in result))},flush=True)


if __name__=='__main__':main()
