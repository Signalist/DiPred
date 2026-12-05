"""Build the scope-study reservation using only catalogue names, sizes, times, and provenance."""
import collections
import csv
import hashlib
import io
import json
import subprocess
from pathlib import Path
from decimal import Decimal,InvalidOperation
import numpy as np
import pyarrow as pa
from reserve import ARCH,DY,OLD,file_ids
from flow import RAW
from state_data import OUT
ROOT=Path(__file__).resolve().parent
V5=ROOT.parent.parent
V4=V5.parent/'transferable_residuals'
GEOS=('controlled_cylinder','cylinder','fsi','foil')
H=lambda b:hashlib.sha256(b).hexdigest()
def canon(fn):
    stem=Path(fn.split(':')[-1]).stem
    ans=[]
    for part in stem.split('_'):
        try:ans.append(str(Decimal(part).normalize().to_eng_string()))
        except InvalidOperation:ans.append(part)
    return '_'.join(ans)
def readreg():
    log=collections.defaultdict(set);finger={};groups=collections.defaultdict(set)
    def register(m,g,f,role):
        key=(m,g,canon(f));log[key].add(role);groups[(m,g)].add(key[2].split('_')[0])
    def read(path):raw=path.read_bytes();finger[path.name+':'+path.parent.name]=H(raw);return json.loads(raw)
    orig=read(OUT/'cache.json')
    for r,part in orig['splits'].items():
        for row in part['rows']:register('real','foil',row['file'],'original/'+r)
    for f in RAW.glob('*.h5'):register('real','foil',f.name,'competition_train_real')
    for f in (RAW.parent/'train_sim').glob('*.h5'):register('numerical','foil',f.name,'competition_train_sim_possible_DiPred')
    p=read(OLD/'panel.json')
    for k,y in p['exclusion'].items():
        z=read(DY/k);assert H((DY/k).read_bytes())==y['sha256']
        for keys in y['keys']:
            for g,f in file_ids(z[keys]):register('real',g,f,'prior/'+k)
    for r in p['selected']:register('real',r['domain'],r['file'],'legacy')
    loc='research/realpde_six_routes_20261117/runs/recoverability_20261118/cross_scene_trajectories.csv'
    buf=subprocess.check_output(['git','show','333934b:'+loc],cwd=DY.parent);finger[loc]=H(buf)
    for r in csv.DictReader(io.StringIO(buf.decode())):register('real',r['scene'],r['file'],'legacy_cross_scene')
    for phase in ('confirm','reserve','foil','settings','paired','sim_fit','sim_validation','confirmation','replication'):
        v4=phase in ('confirm','reserve','foil','settings','paired')
        for r in read((V4 if v4 else V5)/(phase+'_cache.json'))['records']:
            m,g=r['domain'].split('_',1) if phase=='paired' or not v4 else ('real',r['domain'])
            register(m,g,r['file'],phase)
    return log,finger,groups

def metarows(geo,mode):
    names={}
    for f in sorted((ARCH/geo/'hf_dataset'/mode).glob('*.arrow')):
        with pa.memory_map(str(f)) as m:
            schema=pa.ipc.open_stream(m).schema.names
        cols=['sim_id','shape_t','shape_h','shape_w','t']
        with pa.memory_map(str(f)) as m:
            reader=pa.ipc.open_stream(m,options=pa.ipc.IpcReadOptions(included_fields=[schema.index(k) for k in cols]))
            for j,b in enumerate(reader):
                for i,fn in enumerate(b['sim_id'].to_pylist()):
                    t=np.frombuffer(b['t'][i].as_buffer(),'<f8');delta=np.diff(t)
                    if len(delta)==0 or not np.all(delta>0):raise ValueError((geo,mode,fn,'bad cadence'))
                    dt=float(np.mean(delta));stride=1 if geo=='fsi' else max(1,int(round(.02/dt)))
                    dims=[b[k][i].as_py() for k in cols[1:4]];assert len(t)==dims[0]
                    key=canon(fn)
                    if key in names: raise ValueError((geo,mode,'duplicate canonical sim_id',fn,names[key]['file']))
                    names[key]=dict(geometry=geo,modality=mode,domain=mode+'_'+geo,file=fn,group=fn[:-3].split('_')[0],shard=f.name,batch=j,row=i,dims=dims,stride=stride,dt=dt*stride,raw_dt=dt,time_sha256=H(t.tobytes()),t0=float(t[0]),t_last=float(t[-1]),regular=bool(np.allclose(delta*stride,dt*stride,atol=2e-5)),available_frames=len(t[::stride]),shard_size=f.stat().st_size)
    return names

def main():
    ledger,hashes,groups=readreg();records=[];inventory=[];counts=[]
    for g in GEOS:
        for m in ('real','numerical'):
            items=metarows(g,m);roles=collections.defaultdict(list)
            for p in sorted((ARCH/g).glob('*params_'+m+'.json')):
                blob=p.read_bytes();hashes[g+'/'+p.name]=H(blob)
                for name in json.loads(blob):roles[canon(name)].append(p.name.split('_params')[0])
            avail=[]
            for k,r in items.items():
                why=sorted(ledger.get((m,g,k),[]));previous_group=k.split('_')[0] in groups[(m,g)]
                qualified=r['regular'] and r['available_frames']>=40 and not why
                r.update(official=sorted(roles[k]),previous_group=previous_group,previous_scored_or_training_roles=why,qualified=qualified)
                inventory.append(r)
                if qualified:avail.append(r)
            counts.append(dict(geometry=g,modality=m,total=len(items),eligible_upper=len(avail),unseen_group=sum(not r['previous_group'] for r in avail),distinct_groups=len({r['group'] for r in avail})))
            # Each physical file contributes at most once. Issue two disjoint windows in long series.
            # Keep every distinct eligible measured file, up to 12 numerical Re groups per geometry, one setting per Re.
            rank=lambda st:H(('utility-scope/reference-utility/v1/'+g+'/'+m+'/'+st).encode())
            cg=collections.defaultdict(list)
            for a in avail:cg[a['group']].append(a)
            if m=='real':chosen=avail
            else:
                chosen=[]
                for group in sorted(cg,key=lambda nm:(cg[nm][0]['previous_group'],rank(nm)))[:12]:
                    chosen.append(min(cg[group],key=lambda v:rank(v['file'])))
            for v in sorted(chosen,key=lambda a:rank(a['file'])):
                n=v['available_frames'];origins=[0,n-40] if n>=80 else [0]
                w=dict(v);w.update(origins=origins,key=g+'/'+m+'/'+v['file']);records.append(w)
    out=dict(protocol=1,mode='METADATA_ONLY',records=records,counts=counts,exclusions=hashes,original_native_source=H((OUT/'cache.json').read_bytes()),capacity='upper bound until content-equivalence checks after model lock; cannot certify undisclosed backbone pretraining',transforms='Official Arrow u,v unscaled physical, stride with dt near .02, FSI in acquisition units. Area resize to 32x64. Origins first and last 40 non-overlapping available steps; report file as statistical unit.')
    def save(p,s):
        if p.exists() and p.read_text()!=s:raise ValueError('metadata reservation drift: '+p.name)
        p.write_text(s)
    save(ROOT/'reservation.json',json.dumps(out,indent=2)+'\n')
    keys=['domain','file','group','dims','dt','available_frames','official','qualified','previous_group','previous_scored_or_training_roles']
    f=io.StringIO();cw=csv.DictWriter(f,fieldnames=keys,lineterminator='\n');cw.writeheader()
    for r in inventory:cw.writerow({k:r[k] for k in keys})
    save(ROOT/'catalog.csv',f.getvalue())
    print(json.dumps(counts));print(collections.Counter(r['domain'] for r in records))
if __name__=='__main__':main()
