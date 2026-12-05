"""Lock complete candidates before native issue. Iterates one original file at a time."""
import argparse,hashlib,json,os
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from state_data import Native,LinearStageRelease,load_one,predict_cached,acquire,unpack,UNIT,CHECKPOINT,file_hash,digest
from fit_state import WEIGHTS,device,restored
from external_data import read_window
from reserve_panel import ROOT
from well_reserve import WELL
REPO=ROOT.parents[3]
LOCAL=Path(os.environ.get('DIPRED_UTILITY_SCOPE_CACHE','/tmp/dipred-utility-scope-cohorts'))
PHASES=('confirmation','replication')
def unique_write(p,d):
    blob=json.dumps(d,indent=2,sort_keys=True)+'\n'
    if p.is_file() and p.read_text()!=blob:raise RuntimeError(f'Prior lock or cache identity differs: {p}')
    p.write_text(blob)
def freeze(phase,files,endpoints):
    assert phase in PHASES and endpoints.strip() and files
    anchors=list((ROOT/'well_reservation.json',ROOT/'panel_data.py'))
    selection={};w=0
    for p in [Path(v).resolve() for v in files]+anchors:
        if not p.is_file():raise ValueError(f'Missing deployment dependency {p}')
        name=str(p.relative_to(REPO))
        selection[name]=file_hash(p)
        if p.suffix in ('.pt','.pth','.safetensors','.pkl','.json') and p not in anchors:w+=1
    if not w:raise ValueError('Include frozen forecast/selector weights, not just a panel list.')
    unique_write(ROOT/f'well_{phase}_freeze.json',dict(phase=phase,files=selection,endpoints=endpoints,format=1))
def verified(phase):
    path=ROOT/f'well_{phase}_freeze.json'
    spec=json.loads(path.read_text());assert spec['phase']==phase and spec['endpoints'].strip()
    for p,h in spec['files'].items():
        if file_hash(REPO/p)!=h:raise ValueError('Changed model or protocol: '+p)
    assert str((ROOT/'well_reservation.json').relative_to(REPO)) in spec['files']
    return file_hash(path)
def well_read(record):
    import h5py
    p=WELL/'data/test'/record['file'];assert p.stat().st_size==record['shard_size']
    windows=[]
    with h5py.File(p) as f:
        t=f['dimensions/time'][...]
        assert hashlib.sha256(t.tobytes()).hexdigest()==record['coord_sha']['time']
        a=f[record['field_path']];assert list(a.shape)==record['raw_dims']
        for o in record['origins']:
            # Publisher layout T,X,Y,C. DiPred layout C,T,Y,X. Component order stays ux,uy.
            v=torch.from_numpy(a[record['member'],o:o+40]).permute(0,3,2,1).contiguous().float()
            assert v.shape==(40,2,512,256)
            w=F.avg_pool2d(v,(16,4)).transpose(0,1).contiguous()
            assert w.shape==(2,40,32,64) and torch.isfinite(w).all()
            assert torch.allclose(w.mean((-2,-1)).T,v.mean((-2,-1)),atol=3e-6,rtol=2e-5)
            windows.append(w)
    return torch.stack(windows),[float(t[o]) for o in record['origins']]
def cache_record(i,phase):
    return LOCAL/('well_'+phase)/(f'{i:03d}.pt')
def iteration(phase,with_features=False):
    """Returns (issued legally-conditioned tensors, separated y, row metadata). Requires complete freeze."""
    if phase not in PHASES:raise ValueError(phase)
    lock=verified(phase);records=json.loads((ROOT/'well_reservation.json').read_text())['panels'][phase]
    runner=None
    for i,r in enumerate(records):
        dst=cache_record(i,phase);meta=dst.with_suffix('.json');dst.parent.mkdir(parents=True,exist_ok=True)
        if dst.exists() and meta.exists():
            rec=json.loads(meta.read_text());assert rec['lock']==lock and file_hash(dst)==rec['cache_sha'] and rec['key']==r['key']
            data=torch.load(dst,map_location='cpu')
        else:
            if runner is None:
                device();runner=(Native(),restored('direct_long',42),LinearStageRelease(),load_one('simple',42),torch.load(WEIGHTS/'normalization.pt',map_location='cuda'))
            native,direct,linear,simple,norm=runner
            uv,raw_times=well_read(r);x=uv[:,:,:20].contiguous();y=uv[:,:,20:].contiguous()
            with torch.inference_mode():
                z=x.cuda();b,f,l,calls=acquire(native,z,linear);v=b+UNIT*unpack(direct((f-norm['mean'])/norm['scale'])[0]);simple_field=predict_cached(simple,native,z,b);assert calls==4*len(z)
            data=dict(x=x,b=b.cpu(),v=v.cpu(),f=f.cpu(),linear=l.cpu(),simple=simple_field.cpu(),y=y)
            temp=dst.with_suffix('.part');torch.save(data,temp);temp.replace(dst)
            rec=dict(key=r['key'],file=r['file'],lock=lock,cache_sha=file_hash(dst),x_sha=digest(x),y_sha=digest(y),t0=raw_times,dt=r['dt'],member=r['member'],native_forecasts=len(z),denoises=calls,cache=dst.name,normalizer=file_hash(WEIGHTS/'normalization.pt'),DiPred=file_hash(CHECKPOINT),direct=file_hash(WEIGHTS/'direct_long_42_best.pt'),sampler=[99,66,33,0]);unique_write(meta,rec)
        observed={k:data[k] for k in ('x','b','v','linear','simple')}
        if with_features:observed['f']=data['f']
        rows=[dict(phase=phase,domain=r['domain'],modality=r['modality'],geometry=r['geometry'],file=r['file'],group=r['group'],member=r['member'],origin=o,dt=r['dt'],rate=1,source='The Well') for o in r['origins']]
        yield observed,data['y'],rows
def main():
    p=argparse.ArgumentParser();p.add_argument('operation',choices=['freeze','issue']);p.add_argument('phase',choices=PHASES);p.add_argument('--files',nargs='+');p.add_argument('--endpoints',default='');a=p.parse_args()
    if a.operation=='freeze':freeze(a.phase,a.files,a.endpoints)
    else:
        for obs,y,rs in iteration(a.phase):print(rs[0]['file'],obs['x'].shape,flush=True)
        records=[json.loads(cache_record(i,a.phase).with_suffix('.json').read_text()) for i in range(len(json.loads((ROOT/'well_reservation.json').read_text())['panels'][a.phase]))]
        unique_write(ROOT/f'well_{a.phase}_cache.json',dict(records=records,lock=verified(a.phase)))
if __name__=='__main__':main()
