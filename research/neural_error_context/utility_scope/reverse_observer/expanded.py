"""Source expansion from the publishers' train/valid files, with physical-velocity content checks."""
import hashlib
import json
from pathlib import Path
import os
import h5py
import numpy as np
import torch
from torch.nn import functional as F
from utility_scope.score_panel import ROOT
from state_data import Native,acquire,unpack,UNIT,CHECKPOINT,file_hash,digest
from fit_state import WEIGHTS,restored,device
from panel_data import LOCAL as COHORTS
from well_reserve import WELL

HERE=Path(__file__).resolve().parent
CACHE=Path(os.environ.get('DIPRED_REVERSE_CACHE','/tmp/dipred-reverse-observer-v1'))
GROUPS=('shear_flow','rayleigh_benard')
ORIGINS=(0,48,96,160)
def sha(arr):return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()
def rank(s):return hashlib.sha256(('reverse-observer-v1/'+s).encode()).hexdigest()
def write_once(path,data):
    txt=json.dumps(data,indent=2,sort_keys=True)+'\n'
    if path.exists() and path.read_text()!=txt:raise RuntimeError('identity drift: '+str(path))
    path.write_text(txt)
def plan():
    rec=[]
    for group in GROUPS:
        for stage in ('train','valid'):
            bins={}
            for path in sorted((WELL.parent/group/'data'/stage).glob('*.hdf5')):
                with h5py.File(path) as h:
                    field=h['t1_fields/velocity']
                    g=float(h.attrs['Reynolds' if group=='shear_flow' else 'Rayleigh'])
                    assert list(h['dimensions'].attrs['spatial_dims'])==['x','y'] and field.shape[1]==200 and field.shape[-1]==2
                    coords=[h['dimensions/'+k][...] for k in ('x','y','time')]
                    assert all((np.diff(v)>0).all() for v in coords)
                    bins.setdefault(g,[]).append(dict(group=group,split=stage,file=path.name,shape=list(field.shape),param=g,size=path.stat().st_size,coord_hash=[sha(v) for v in coords],dt=float(np.median(np.diff(coords[-1])))))
            for g,files in sorted(bins.items()):
                # Distinct parameter files across train/validation where possible (the underlying official split is already distinct).
                files.sort(key=lambda r:rank(group+'/'+r['file']))
                for f in (files[:2] if stage=='train' else files[2:4]):
                    pool=sorted(range(f['shape'][0]),key=lambda i:rank(stage+f['file']+str(i)))
                    for member in pool[:3 if stage=='train' else 1]:rec.append(dict(**f,member=member,origins=ORIGINS))
    write_once(HERE/'expanded_plan.json',{'records':rec,'roles':'Official training and validation members only. The same system labels as prior shear and convection development. Existing test members stay outside training.'})
    return rec

def fingerprints(uv):
    # layout windows, component, time, y, x. Screening uses overlapping registered times 0 and 160 in every source.
    v=uv[[0,-1]].transpose(1,2).contiguous().view(-1,2,32,64).numpy()
    return {sha(z) for z in v},v[:, :, ::4, ::4].copy()
def prior_cases():
    entries=[]
    for folder in ('well_confirmation','well_replication','rayleigh_benard'):
        for path in sorted((COHORTS/folder).glob('*.pt')):
            data=torch.load(path,map_location='cpu');uv=torch.cat((data['x'],data['y']),2)
            if len(uv)!=2:raise ValueError(str(path))
            entries.append((folder+'/'+path.name,*fingerprints(uv)))
    return entries

def read(r):
    path=WELL.parent/r['group']/'data'/r['split']/r['file']
    assert path.stat().st_size==r['size']
    with h5py.File(path) as h:
        assert all(sha(h['dimensions/'+k][...])==q for k,q in zip(('x','y','time'),r['coord_hash']))
        f=h['t1_fields/velocity'];assert list(f.shape)==r['shape']
        pool=(16,4) if r['group']=='shear_flow' else (4,8)
        fields=[]
        for o in r['origins']:
            z=torch.from_numpy(f[r['member'],o:o+40]).permute(0,3,2,1).contiguous().float()
            p=F.avg_pool2d(z,pool);assert p.shape==(40,2,32,64) and torch.isfinite(p).all()
            fields.append(p.transpose(0,1))
        return torch.stack(fields)

@torch.inference_mode()
def run():
    records=plan();device()
    cache=CACHE/'expanded';cache.mkdir(exist_ok=True,parents=True)
    src=dict(code=file_hash(Path(__file__)),plan=file_hash(HERE/'expanded_plan.json'),native=file_hash(CHECKPOINT),
             norm=file_hash(WEIGHTS/'normalization.pt'),direct=file_hash(WEIGHTS/'direct_long_42_best.pt'),denoises=[99,66,33,0])
    engine=Native();net=restored('direct_long',42);norm=torch.load(WEIGHTS/'normalization.pt',map_location='cuda')
    seen=prior_cases();ledger=[]
    # Test content and official validation have priority over tuning and fitting cases.
    for n,r in sorted(enumerate(records),key=lambda t:t[1]['split']=='train'):
        key='/'.join([r['group'],r['split'],r['file'],str(r['member'])]);uv=read(r);finger,p=fingerprints(uv)
        matches=[];p=p.astype('float64')
        for old,fs,q in seen:
            overlap=len(finger&fs);dist=np.linalg.norm(p-q)/max(np.linalg.norm(p),np.linalg.norm(q),1e-12)
            if overlap>=5 or dist<1e-5:matches.append([old,overlap,float(dist)])
        report=dict(**r,key=key,cache=f'{n:03d}.pt',velocity=digest(uv),excluded=bool(matches),matches=matches)
        if not matches:
            seen.append((key,finger,p));x=uv[:,:,:20].contiguous();y=uv[:,:,20:].contiguous();z=x.cuda()
            b,f,_,count=acquire(engine,z);assert count==len(x)*4
            v=b+UNIT*unpack(net((f-norm['mean'])/norm['scale'])[0])
            dst=cache/report['cache'];torch.save(dict(x=x,y=y,b=b.cpu(),v=v.cpu()),dst)
            report.update(input=digest(x),target=digest(y),native_calls=len(x),denoises=count,sha=file_hash(dst))
        ledger.append(report);print(key,'excluded' if matches else 'included',flush=True)
    (HERE/'expanded_ledger.json').write_text(json.dumps(dict(identity=src,record=ledger),indent=2)+'\n')
def iterate(role):
    manifest=json.loads((HERE/'expanded_ledger.json').read_text())
    for r in manifest['record']:
        if r['excluded'] or r['split']!=role:continue
        path=CACHE/'expanded'/r['cache']
        assert file_hash(path)==r['sha']
        data=torch.load(path,map_location='cpu')
        rows=[dict(domain=r['group'],file=r['file'],member=r['member'],group=r['param'],origin=o,rate=1,dt=r['dt'],modality='numerical') for o in r['origins']]
        yield data,rows
if __name__=='__main__':run()
