"""Prospectively bind and independently issue original NTNU or MeshGraphNets trajectories."""
import hashlib,json,os,sys
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent));sys.path.insert(0,str(HERE))
from panel_data import REPO,LOCAL,file_hash,unique_write,digest,device,Native,restored,LinearStageRelease,load_one,WEIGHTS,acquire,unpack,UNIT,CHECKPOINT,predict_cached

ROLES={'ntnu':('reservation.json','records'),'meshgraphnets':('mesh_reservation.json','selected')}

def dependencies(role):
    if role not in ROLES:raise ValueError(role)
    names=['new_panel.py','velocity_sources.py','range_zip.py','mesh_geometry.py','sampling_protocol.json',ROLES[role][0]]
    if role=='meshgraphnets':names+=['mesh_geometry.json','mesh_register.py']
    else:names+=['archive_registration.py','publisher_inventory.json','publisher_experiment3.txt']
    return {name:file_hash(HERE/name) for name in names}

def model_hashes(path):
    model=json.loads(path.read_text());fs=model.get('files');assert isinstance(fs,dict) and fs,'Expected a prospective candidate/controls files mapping.'
    for name,h in fs.items():
        p=REPO/name;assert p.is_file() and file_hash(p)==h,('Model dependency changed',name)
    return file_hash(path)

def bind(role,model_lock):
    path=Path(model_lock).resolve();stamp=model_hashes(path);deps=dependencies(role)
    payload=dict(role=role,model=str(path.relative_to(REPO)),model_sha256=stamp,protocol_files=deps,
                 frozen_native=file_hash(CHECKPOINT),frozen_direct=file_hash(WEIGHTS/'direct_long_42_best.pt'),
                 source_normalization=file_hash(WEIGHTS/'normalization.pt'),source_forecast_adapter=file_hash(HERE.parent/'panel_data.py'))
    unique_write(HERE/(role+'_binding.json'),payload);return file_hash(HERE/(role+'_binding.json'))

def verified(role):
    path=HERE/(role+'_binding.json');d=json.loads(path.read_text());assert role==d['role'];assert dependencies(role)==d['protocol_files']
    assert model_hashes(REPO/d['model'])==d['model_sha256']
    assert file_hash(CHECKPOINT)==d['frozen_native'] and file_hash(WEIGHTS/'direct_long_42_best.pt')==d['frozen_direct'] and file_hash(WEIGHTS/'normalization.pt')==d['source_normalization'] and file_hash(HERE.parent/'panel_data.py')==d['source_forecast_adapter'];return file_hash(path)

def row_meta(role,r,o):
    if role=='ntnu':
        j=r['origins'].index(o);t=r['raw_window_times'][j];return dict(phase=role,domain='real_ntnu_wave_channel',group=r['condition'],modality='real',geometry='water_wave_channel',file=r['file'],member=r['replicate'],origin=o,dt=r['dt_median'],raw_first=t[0],raw_boundary=t[19],raw_last=t[39],rate=1)
    name=f"cylinder_flow_test_{r['record']:03d}";return dict(phase=role,domain='numerical_meshgraphnets_wake',group='cylinder_flow',modality='numerical',geometry='cylinder',file=name,member=r['record'],origin=o,dt=.01,raw_first=o*.01,raw_boundary=(o+19)*.01,raw_last=(o+39)*.01,rate=1)

@torch.inference_mode()
def iteration(role):
    """Yield (obs, target, metadata) per eligible original acquisition, up to two registered 20→20 windows."""
    import velocity_sources
    locked=verified(role);filename,key=ROLES[role];records=json.loads((HERE/filename).read_text())[key];runner=None;receipts=[]
    dst=LOCAL/(role+'_frozen_issue');dst.mkdir(parents=True,exist_ok=True)
    for i,r in enumerate(records):
        path=dst/f'{i:03d}.pt';header=path.with_suffix('.json');identity=(r['file'] if role=='ntnu' else str(r['record']))
        if header.is_file():
            rec=json.loads(header.read_text());assert rec['binding']==locked and rec['registered_identity']==identity
            if rec['cache_sha']:
                assert file_hash(path)==rec['cache_sha'];raw=torch.load(path,map_location='cpu');xs=raw['x'];assert digest(xs)==rec['x_sha'] and digest(raw['y'])==rec['y_sha']
            else:raw=None
        else:
            physical,checks=(velocity_sources.ntnu(r) if role=='ntnu' else velocity_sources.mesh(r));keep=[row['origin'] for row in checks if row['keep']];assert len(keep)==len(physical);rec=dict(binding=locked,registered_identity=identity,source_member=r['replicate'] if role=='ntnu' else r['record'],coverage=checks,eligible_origins=keep,cache_sha=None,forecasts=0,denoises=0);raw=None
            if keep:
                xy=torch.from_numpy(np.stack(physical));x,y=xy[:,:,:20].contiguous(),xy[:,:,20:].contiguous();assert x.isfinite().all() and y.isfinite().all()
                if runner is None:
                    device();runner=(Native(),restored('direct_long',42),LinearStageRelease(),load_one('simple',42),torch.load(WEIGHTS/'normalization.pt',map_location='cuda'))
                native,direct,linear,simple,norm=runner;z=x.cuda();b,f,l,count=acquire(native,z,linear);assert count==4*len(x)
                v=b+UNIT*unpack(direct((f-norm['mean'])/norm['scale'])[0]);raw=dict(x=x,y=y,b=b.cpu(),f=f.cpu(),v=v.cpu(),linear=l.cpu(),simple=predict_cached(simple,native,z,b).cpu());assert all(torch.isfinite(val).all() for val in raw.values())
                tmp=path.with_suffix('.partial');torch.save(raw,tmp);tmp.replace(path);rec.update(cache_sha=file_hash(path),x_sha=digest(x),y_sha=digest(y),forecasts=len(x),denoises=count)
            unique_write(header,rec)
        receipts.append(rec)
        if raw is not None:yield {k:v for k,v in raw.items() if k!='y'},raw['y'],[row_meta(role,r,o) for o in rec['eligible_origins']]
    unique_write(HERE/(role+'_cache.json'),dict(role=role,binding=locked,records=receipts))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('operation',choices=['bind','issue']);p.add_argument('role',choices=ROLES);p.add_argument('lock',nargs='?');args=p.parse_args()
    if args.operation=='bind':print(bind(args.role,args.lock))
    else:
        for obs,y,rows in iteration(args.role):print(args.role,rows[0]['file'],list(y.shape),flush=True)
