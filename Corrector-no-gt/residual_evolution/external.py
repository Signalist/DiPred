"""Frozen zero-shot transfer to Caltech independent PIV bursts, acquired by verified HTTP ranges."""
import argparse
import concurrent.futures as cf
import hashlib
import io
import json
import os
import re
import time
import urllib.request as request
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from flow import Native,CHECKPOINT
from spatial_subspace.common import Background,WEIGHTS as EARLIER
from .core import ROOT,OUT,WEIGHTS
from .controlled import digest
from .score import create,release,window_stats

GROUPS=[240,650,910,1280,1890,2520]
ARMS=['native','analogsplit','analogdiagonal','A','distill','direction_plus','direction_minus',
      'direction_energy','direction_shuffle','direction_fixed','direction_shared','frame_norm','flat']
CACHE=Path(os.environ.get('DIPRED_CALTECH_CACHE',ROOT.parent/'.cache/caltech-piv'))
SEAL=OUT/'external_freeze.json'
BASE='https://data.caltech.edu/records/g2z1f-nex65/files/'
SEEDS=[42,109,7]


def dependencies():
    files=[ROOT/k for k in ('external.py','score.py','intervention.py','position.py','propagate.py','core.py')]
    files += [ROOT.parent/'spatial_subspace'/k for k in ('projection.py','common.py','patches.py')]
    files += [ROOT.parent/k for k in ('flow.py','analog.py','correct.py','neural.py','models/flow_templates.pt',
              'models/analogsplit_s20_seed42_r1.pt','models/analogdiagonal_s20_seed42_r1.pt')]
    files += [CHECKPOINT,EARLIER/'projector_location.pt']
    for s in SEEDS:
        files += [(EARLIER if s!=7 else WEIGHTS)/f'A_{s}.pt',WEIGHTS/f'distill_{s}.json',WEIGHTS/f'directional_{s}.pt']
        if s!=42:files += [WEIGHTS/f'location_{s}.pt']
    return {str(p.relative_to(ROOT.parent) if ROOT.parent in p.parents else p.name):digest(p) for p in files}


def seal():
    cfg=dict(source='10.22002/g2z1f-nex65',reynolds=GROUPS,burst_indices=['0','floor(number_of_bursts/2)'],
             within_burst_start=0,steps=80,resize='area from native array order to 32x64',scale='median NACA train-template RMS / prefix RMS',
             seeds=SEEDS,arms=ARMS,primary='first20 MSE of direction_plus versus minus, energy and distill; secondary frames 1-80',
             clustering='average two bursts and training seeds within Reynolds number; n=6',
             files=dependencies())
    if SEAL.exists():assert json.loads(SEAL.read_text())==cfg
    SEAL.write_text(json.dumps(cfg,indent=2)+'\n')


def getrange(url,lo,hi,attempts=8):
    for i in range(attempts):
        try:
            req=request.Request(url,headers={'Range':f'bytes={lo}-{hi}','User-Agent':'Mozilla/5.0 (scientific data replication)'})
            with request.urlopen(req,timeout=28) as r:
                data=r.read(hi-lo+2);content=r.getheader('Content-Range','')
                assert r.status==206 and content.startswith(f'bytes {lo}-{hi}/') and len(data)==hi-lo+1,(r.status,content)
                return data,r.geturl(),int(content.split('/')[-1])
        except Exception:
            if i==attempts-1:raise
            time.sleep(min(i+1,4))


def acquire(reynolds):
    CACHE.mkdir(parents=True,exist_ok=True)
    name=f'Re_{reynolds}.h5';url=BASE+name+'?download=1'
    final=CACHE/f'{reynolds}.npz';manifest=CACHE/f'{reynolds}.json'
    if final.exists() and manifest.exists():
        info=json.loads(manifest.read_text())
        assert digest(final)==info['npz_sha256']
        return info
    data,endpoint,total=getrange(url,0,65535)
    meta=CACHE/f'metadata_{reynolds}.h5'
    with meta.open('wb') as h:h.write(data);h.truncate(total)
    with h5py.File(meta) as h:
        mapping={k:(h[k].shape,h[k].dtype.str,h[k].id.get_offset(),h[k].chunks) for k in ['u_x','u_y']}
    shape=mapping['u_x'][0]
    assert shape==mapping['u_y'][0] and shape[1]==100 and all(v[2] is not None and v[3] is None for v in mapping.values())
    bursts=[0,shape[0]//2];arrays={}
    sources={}
    for j in bursts:
        channels=[]
        for key,(shape,kind,offset,_) in mapping.items():
            count=int(np.prod(shape[1:])*np.dtype(kind).itemsize)
            lo=offset+j*count
            def read(part):
                left=lo+part;right=lo+min(part+2**21,count)-1
                try:
                    return getrange(endpoint,left,right,attempts=3)[0]
                except Exception:
                    return getrange(url+f'&range={left}',left,right,attempts=6)[0]
            with cf.ThreadPoolExecutor(3) as executor:
                buf=b''.join(executor.map(read,range(0,count,2**21)))
            sources[f'{j}_{key}']=hashlib.sha256(buf).hexdigest()
            value=np.frombuffer(buf,dtype=kind).reshape(shape[1:])
            if not np.isfinite(value).all():raise ValueError((name,j,key,'non-finite published velocities'))
            channels.append(value)
        xy=torch.from_numpy(np.stack(channels)).float()
        arrays[str(j)]=F.interpolate(xy,size=(32,64),mode='area').numpy()
    temp=CACHE/f'{reynolds}.tmp.npz'
    np.savez_compressed(temp,**arrays);os.replace(temp,final)
    info=dict(file=name,record='10.22002/g2z1f-nex65',bytes=total,shape=list(shape),bursts=bursts,
              slice_sha256=sources,npz_sha256=digest(final))
    manifest.write_text(json.dumps(info,indent=2)+'\n')
    print('cached',name,shape,bursts,flush=True)
    return info


@torch.no_grad()
def score():
    cfg=json.loads(SEAL.read_text());assert cfg['files']==dependencies()
    native,bg=Native(),Background()
    allx=[];tags=[]
    for group in GROUPS:
        meta=json.loads((CACHE/f'{group}.json').read_text())
        path=CACHE/f'{group}.npz';assert meta['npz_sha256']==digest(path)
        with np.load(path) as values:
            for j in meta['bursts']:
                allx.append(torch.tensor(values[str(j)][:,:20]))
                tags.append((group,j))
    x=torch.stack(allx).cuda()
    gain=bg.templates.speed.median()/x.square().sum(1).mean((1,2,3)).sqrt()
    scale=gain.reshape(-1,1,1,1,1)
    released={}
    for seed in SEEDS:
        for arm in ARMS:
            if seed!=42 and arm in ('native','analogsplit','analogdiagonal'):continue
            policy=create(arm,seed,bg);chunks=[]
            for s in range(0,len(x),4):
                i=x[s:s+4]*scale[s:s+4];mu=bg.memory(i)
                chunks.append(torch.cat(list(release(native,bg,policy,i,mu,80)),2)/scale[s:s+4])
            released[seed,arm]=torch.cat(chunks).cpu()
    ys=[]
    for group,j in tags:
        with np.load(CACHE/f'{group}.npz') as data:ys.append(torch.tensor(data[str(j)][:,20:100]))
    y=torch.stack(ys);x=x.cpu()
    windows=[];frames=[]
    for (seed,arm),p in released.items():
        lp=lt=x[:,:,-1]
        for t in range(0,80,20):
            pr=p[:,:,t:t+20];tr=y[:,:,t:t+20]
            stats=window_stats(pr,tr,lp,lt)
            mat=torch.stack(list(stats.values()),1).numpy();mse=(pr-tr).square().mean((1,3,4))
            lp,lt=pr[:,:,-1],tr[:,:,-1]
            for i,(group,j) in enumerate(tags):
                key=dict(re=group,burst=j,method=arm,seed=seed)
                windows.append(dict(key,first=t+1,gain=float(gain[i]),**dict(zip(stats,mat[i]))))
                frames.extend(dict(key,lead=t+k+1,mse=float(mse[i,k])) for k in range(20))
    pd.DataFrame(windows).to_csv(OUT/'external_windows.csv.gz',index=False)
    pd.DataFrame(frames).to_csv(OUT/'external_frames.csv.gz',index=False)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['freeze','acquire','score']);args=p.parse_args()
    if args.action=='freeze':seal()
    if args.action=='acquire':
        assert json.loads(SEAL.read_text())['files']==dependencies()
        with cf.ThreadPoolExecutor(3) as ex:metadata=list(ex.map(acquire,GROUPS))
        (OUT/'external_sources.json').write_text(json.dumps(metadata,indent=2)+'\n')
    if args.action=='score':score()
