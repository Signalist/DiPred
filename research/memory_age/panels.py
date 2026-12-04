"""Read registered records, verify their native clock, then roll out the frozen P20."""
import numpy as np
import pyarrow as pa
import torch
from torch.nn import functional as F
from research.structured_residual.core import Native
from research.window_transfer.panels import ROOT
from .common import OUT,CACHE,parent


def locked():
    reg=parent.read_json(OUT/'registration.json')
    lock=parent.read_json(OUT/'freeze.json')
    assert lock['registration']==parent.digest(OUT/'registration.json')
    return reg['chosen']


@torch.no_grad()
def acquire():
    from .lock import check
    check()
    chosen=locked();archive=CACHE/'panels';archive.mkdir(parents=True,exist_ok=True)
    native=Native(device=parent.DEVICE);records=[]
    for r in chosen:
        name=r['domain']+'-'+r['file']
        with pa.memory_map(str(ROOT/r['domain']/'hf_dataset/real'/r['shard'])) as m:
            rd=pa.ipc.open_stream(m,options=pa.ipc.IpcReadOptions(included_fields=[0,1,2,13]))
            for _ in range(r['batch']+1):bb=rd.read_next_batch()
            i=r['row'];assert bb['sim_id'][i].as_py()==r['file']
            t=np.frombuffer(bb['t'][i].as_buffer(),'<f8')[::r['stride']]
            assert len(t)==r['frames'] and np.isclose(t[0],r['t0']) and np.allclose(np.diff(t),parent.DT)
            x=np.stack([np.frombuffer(bb[ch][i].as_buffer(),'<f4').reshape(r['dims'])[::r['stride']] for ch in ('u','v')],1)
            x=F.interpolate(torch.from_numpy(x),size=(32,64),mode='area')
        assert x.isfinite().all()
        h=[];b=[];y=[]
        for s in range(0,len(x)-219,200):
            history=x[s:s+20].transpose(0,1).contiguous()
            ctx=history.unsqueeze(0).to(parent.DEVICE);blocks=[]
            for _ in range(10):
                ctx=native(ctx);blocks.append(ctx.squeeze(0).cpu())
            h.append(history);b.append(torch.stack(blocks))
            y.append(x[s+20:s+220].reshape(10,20,2,32,64).transpose(1,2).contiguous())
        file=archive/(name+'.pt');torch.save(tuple(map(torch.stack,(h,b,y))),file)
        records.append(dict(file=name,domain=r['domain'],frames=len(x),rounds=len(h),t0=float(t[0]),
                            movement=float(x.diff(dim=0).double().square().mean()),trajectory_sha=parent.array_hash(x),sha=parent.digest(file)))
    assert len({r['trajectory_sha'] for r in records})==len(records) and all(r['movement']>0 and r['rounds']==4 for r in records)
    parent.save_json(OUT/'expanded.json',dict(files=records,backbone=native.provenance()))
    print('expanded',len(records),flush=True)


def stream(role):
    if role!='expanded':return parent.stream(role)
    tensors=[[],[],[]];ids=[];prev=[];ts=[]
    for r in parent.read_json(OUT/'expanded.json')['files']:
        p=CACHE/'panels'/(r['file']+'.pt')
        assert parent.digest(p)==r['sha']
        fields=torch.load(p)
        for buf,x in zip(tensors,fields):buf.append(x)
        for k in range(r['rounds']):
            prev.append(len(ids)-1 if k else -1)
            ids.append((r['file'],r['domain'],200*k,False));ts.append(r['t0']+(200*k+19)*parent.DT)
    return tuple(torch.cat(x).to(parent.DEVICE) for x in tensors),ids,torch.tensor(prev,device=parent.DEVICE),torch.tensor(ts,device=parent.DEVICE)


if __name__=='__main__':parent.setup();acquire()
