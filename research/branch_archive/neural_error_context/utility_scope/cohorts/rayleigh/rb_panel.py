"""Bind a separate full model lock, then issue registered convection records without auxiliary fields."""
import hashlib,json,os,sys
from pathlib import Path
from collections import defaultdict
import h5py,numpy as np,torch
from torch.nn import functional as F
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent))
from panel_data import REPO,LOCAL,unique_write,file_hash,digest,Native,restored,LinearStageRelease,load_one,WEIGHTS,device,acquire,unpack,UNIT,predict_cached,CHECKPOINT
if __package__:
    from .register_metadata import ARCH
else:
    from register_metadata import ARCH
REG=HERE/'reservation.json';BIND=HERE/'binding.json';CACHE=LOCAL/'rayleigh_benard'
def check_model(path):
    spec=json.loads(path.read_text())
    if not spec.get('files'):raise ValueError('Model lock requires a files object mapping repo-relative dependencies to SHA-256.')
    files=spec['files']
    if not isinstance(files,dict):raise ValueError('Expected {path: sha256} files.')
    for p,v in files.items():
        target=REPO/p
        if not target.is_file() or file_hash(target)!=v:raise ValueError('Changed model dependency: '+str(target))
    return file_hash(path)
def bind(model_lock):
    path=Path(model_lock).resolve();sha=check_model(path)
    if path.name!='prospective_lock.json' or path.parent.name!='fixed_center':raise ValueError('Expected fixed_center/prospective_lock.json.')
    unique_write(BIND,dict(model=str(path.relative_to(REPO)),model_sha=sha,reservation=file_hash(REG),loader=file_hash(Path(__file__)),metadata=file_hash(HERE/'register_metadata.py')))
    return file_hash(BIND)
def verified():
    lock=json.loads(BIND.read_text());path=REPO/lock['model']
    if (lock['model_sha'],lock['reservation'],lock['loader'],lock['metadata'])!=(check_model(path),file_hash(REG),file_hash(Path(__file__)),file_hash(HERE/'register_metadata.py')):raise ValueError('Convection binding no longer matches')
    return file_hash(BIND)
def obtain(r):
    path=ARCH/'data/test'/r['file'];assert path.stat().st_size==r['bytes']
    selected={t for s in r['origins'] for t in range(s,s+40)}
    fields={};rawhash=[];pooledhash=[];rm=hashlib.sha256();pm=hashlib.sha256()
    with h5py.File(path) as h:
        assert float(h.attrs['Rayleigh'])==r['rayleigh'] and float(h.attrs['Prandtl'])==r['prandtl']
        assert list(h['dimensions'].attrs['spatial_dims'])==['x','y']
        for name in ('x','y','time'):
            v=h['dimensions/'+name][...];assert hashlib.sha256(v.tobytes()).hexdigest()==r[name+'_sha']
        t=h['dimensions/time'][...];assert np.array_equal(t,r['times'])
        velds=h[r['velocity_dataset']];assert list(velds.shape)==r['dims']
        for start in range(0,200,5):
            uv=np.asarray(velds[r['member'],start:start+5]);assert np.isfinite(uv).all()
            full=torch.from_numpy(uv).permute(0,3,2,1).contiguous().float()
            pool=F.avg_pool2d(full,(4,8)).contiguous();assert pool.shape[1:]==(2,32,64)
            assert torch.allclose(pool.mean((-1,-2)),full.mean((-1,-2)),atol=2e-6,rtol=2e-5)
            pm.update(pool.numpy().tobytes());rm.update(uv.tobytes())
            for j,a in enumerate(pool):
                rawhash.append(hashlib.sha256(np.ascontiguousarray(uv[j]).tobytes()).hexdigest());pooledhash.append(hashlib.sha256(a.numpy().tobytes()).hexdigest())
                if start+j in selected:fields[start+j]=a.clone()
    windows=torch.stack([torch.stack([fields[j] for j in range(o,o+40)],1) for o in r['origins']])
    audit=dict(file=r['file'],member=r['member'],raw_full=rm.hexdigest(),pooled_full=pm.hexdigest(),raw_hashes=rawhash,pooled_hashes=pooledhash)
    return windows,audit
@torch.inference_mode()
def iteration():
    """One (legally issued fields, future supervision for scoring, two row identities) per original file."""
    locked=verified();records=json.loads(REG.read_text())['records'];CACHE.mkdir(exist_ok=True,parents=True);runner=None;receipts=[]
    for j,r in enumerate(records):
        dst=CACHE/f'{j:03d}.pt';hdr=dst.with_suffix('.json')
        if dst.is_file() and hdr.is_file():
            rec=json.loads(hdr.read_text());assert rec['lock']==locked and rec['file']==r['file'] and rec['cache_sha']==file_hash(dst)
            raw=torch.load(dst,map_location='cpu')
        else:
            uv,audit=obtain(r);x=uv[:,:,:20].contiguous();y=uv[:,:,20:].contiguous()
            if runner is None:
                device();runner=(Native(),restored('direct_long',42),LinearStageRelease(),load_one('simple',42),torch.load(WEIGHTS/'normalization.pt',map_location='cuda'))
            native,direct,linear,simple,norm=runner;z=x.cuda()
            b,f,l,calls=acquire(native,z,linear);assert calls==4*len(z)
            v=b+UNIT*unpack(direct((f-norm['mean'])/norm['scale'])[0]);raw=dict(x=x,y=y,b=b.cpu(),v=v.cpu(),linear=l.cpu(),simple=predict_cached(simple,native,z,b).cpu())
            assert all(a.isfinite().all() for a in raw.values());tmp=dst.with_suffix('.part');torch.save(raw,tmp);tmp.replace(dst)
            unique_write(dst.with_suffix('.identity.json'),audit)
            rec=dict(lock=locked,file=r['file'],member=r['member'],cache_sha=file_hash(dst),x_sha=digest(x),y_sha=digest(y),full_identity=file_hash(dst.with_suffix('.identity.json')),native_calls=len(z),denoises=calls,native_identity=file_hash(CHECKPOINT),direct_identity=file_hash(WEIGHTS/'direct_long_42_best.pt'),norm_identity=file_hash(WEIGHTS/'normalization.pt'));unique_write(hdr,rec)
        receipts.append(rec)
        t=np.array(r['times'])
        rows=[dict(phase='rayleigh_benard',domain=r['domain'],group=r['group'],modality=r['modality'],geometry=r['geometry'],file=r['file'],member=r['member'],origin=o,dt=float(np.median(np.diff(t[o:o+40]))),raw_first=float(t[o]),raw_boundary=float(t[o+19]),raw_last=float(t[o+39]),rate=1,rayleigh=r['rayleigh'],prandtl=r['prandtl']) for o in r['origins']]
        yield {k:v for k,v in raw.items() if k!='y'},raw['y'],rows
    unique_write(HERE/'cache.json',dict(records=receipts,lock=locked))
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('operation',choices=['bind','issue']);p.add_argument('model',nargs='?');a=p.parse_args()
    if a.operation=='bind':print(bind(a.model))
    else:
        for obs,y,meta in iteration():print(meta[0]['file'],obs['x'].shape,y.shape,flush=True)
