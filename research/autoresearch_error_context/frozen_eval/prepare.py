"""Materialize and seal the registered issue/scoring data. The index is written last."""
import argparse
import hashlib
import os
import time
from collections import defaultdict
from pathlib import Path
import torch
from registry import CACHE, ROOT, read, save, sha
from release import Endpoints,timing
from external_data import read_window

def fingerprint(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
def admitted(role):
    if role not in ('fit','validation') and not (ROOT/'candidate_lock.json').exists():
        raise ValueError('Outcome access requires a committed candidate lock')
def fields(t):
    return {k:v.cpu().contiguous() for k,v in t.items()}

@torch.inference_mode()
def prepare(role):
    admitted(role)
    records=read(ROOT/'frozen_eval/splits.json')[role]
    target=CACHE/role
    target.mkdir(parents=True,exist_ok=True)
    index=ROOT/'frozen_eval'/('data_'+role+'.json')
    if index.exists():
        for rr in read(index):
            assert sha(target/rr['object'])==rr['sha256']
        return
    m=Endpoints()
    source_raw=None
    seen={}
    receipts=[]
    for j,r in enumerate(records):
        dst=target/(str(j)+'.pt')
        ids=('domain','group','file','rate')
        meta=[dict({k:r[k] for k in ids},origin=o) for o in r['origins']]
        seed=199711+int(hashlib.sha256(str((r['domain'],r['file'],r['rate'])).encode()).hexdigest()[:7],16)
        obs_sha=None
        if r['kind']=='archive':
            uv,_=read_window(r,r['origins'])
            x,y=uv[:,:,:20].cuda().contiguous(),uv[:,:,20:].contiguous()
            obs_sha=sha_archive_row(r)
            original=None
        else:
            path=r['path']
            if path not in seen:
                seen[path]=sha(path)
            assert seen[path]==r['sha256'],path
            if r['kind']=='source':
                if source_raw is None or source_raw[0]!=path:
                    source_raw=(path,torch.load(path,map_location='cpu'))
                raw=source_raw[1]
            else:raw=torch.load(path,map_location='cpu')
            idx=r['indices']
            x,y=raw['x'][idx].contiguous().cuda(),raw['y'][idx].contiguous()
            original=raw
        start=time.perf_counter()
        # The published simulation tensors were issued in whole-file batches. Match
        # that batch convention before indexing to avoid batch-kernel roundoff.
        if r['kind']=='simulation':
            (bb,vv),elapsed=timing(lambda:m.bv(original['x'].cuda().contiguous()))
            b,v=bb[idx],vv[idx]
            native_time=elapsed
        else:
            (b,v),native_time=timing(lambda:m.bv(x))
        if original is not None:
            assert torch.allclose(b.cpu(),original['b'][idx],atol=2e-5,rtol=1e-5)
            if 'v' in original:assert torch.allclose(v.cpu(),original['v'][idx],atol=2e-5,rtol=1e-5)
        p,base_time=timing(lambda:m.full(x,b,v))
        support,support_time=timing(lambda:m.support(x))
        extra={}
        if role!='fit':
            p['flow_a32']=m.wide(x,p,seed)
        if role in ('outer','fresh','old_panel','validation'):
            from scores import queries
            # A single iid full-field ensemble answers every registered query.
            member=m.native_members(x,seed+61)
            extra['native_queries']=queries(member).cpu()
            del member
        if role=='fit':p={k:p[k] for k in ('history','ridge','anchor')}
        costs=dict(native_seconds=native_time,full_controls_seconds=base_time,support_seconds=support_time,
            raw_seconds=time.perf_counter()-start,full_native_denoises=4*len(x),support_native_denoises=8*len(x),
            native_ensemble_denoises=(0 if role=='fit' else 128*len(x)))
        frame_ids=[]
        for xx,yy in zip(x.cpu(),y):
            frame_ids.append([fingerprint(f) for f in torch.cat((xx,yy),1).transpose(0,1)])
        payload=dict(x=x.cpu(),y=y,p=fields(p),support=support.cpu(),rows=meta,**extra)
        tmp=dst.with_suffix('.tmp')
        torch.save(payload,tmp);os.replace(tmp,dst)
        receipts.append(dict(object=dst.name,sha256=sha(dst),rows=meta,frames=frame_ids,
            raw_uv_sha256=obs_sha,source_sha256=r.get('sha256'),cost=costs))
        if j%15==0:print(role,j+1,len(records),flush=True)
    save(index,receipts)

def sha_archive_row(r):
    import pyarrow as pa
    archive=Path(os.environ['PIV_ARCHIVE'])/r['geometry']/'hf_dataset'/r['modality']/r['shard']
    h=hashlib.sha256()
    with pa.memory_map(str(archive)) as f:
        stream=pa.ipc.open_stream(f,options=pa.ipc.IpcReadOptions(included_fields=[0,1,2]))
        for _ in range(r['batch']+1):batch=stream.read_next_batch()
        assert batch['sim_id'][r['row']].as_py()==r['file']
        for k in ('u','v'):h.update(batch[k][r['row']].as_buffer())
    return h.hexdigest()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('roles',nargs='+')
    for role in p.parse_args().roles:prepare(role)
