"""Register independent geometries from timestamps/names before decoding velocity."""
import os,re,subprocess,sys
import pyarrow as pa
import numpy as np
import torch
from torch.nn import functional as F
from research.structured_residual.core import Native
from .common import *

ROOT=Path(os.environ.get('PIV_ARCHIVE','../../OLD/DATASET-5PDE'))
DOMAINS=('cylinder','controlled_cylinder')


def add_reuse(reg):
    # The fresh-name screen remains in the registry, including its empty outcome.
    transfer=[]
    if not reg['selected']:
        for domain in DOMAINS:
            rows=sorted((r for r in reg['inventory'] if r['domain']==domain and r['frames']>868 and
                         r['reason']=='parent tracked text'),key=lambda x:(float(x['file'].split('_')[0].split('.')[0]),x['file']))
            transfer.extend(rows[i] for i in np.linspace(0,len(rows)-1,min(6,len(rows))).round().astype(int))
    reg['previously_catalogued_transfer']=transfer
    save_json(OUT/'panels.json',reg)


def register():
    parent=read_json(HERE/'protocol.json')['parent']
    found=subprocess.run(['git','grep','-I','-h','-o','-E','[0-9]+([_.][0-9]+)*[.]h5',parent,'--',
                          '*.csv','*.json','*.md','*.py'],stdout=subprocess.PIPE,text=True)
    assert found.returncode in (0,1)
    used=set(re.findall(r'[0-9]+(?:[_.][0-9]+)*[.]h5',found.stdout))
    inventory=[];selected=[]
    for domain in DOMAINS:
        for path in sorted((ROOT/domain/'hf_dataset/real').glob('*.arrow')):
            with pa.memory_map(str(path)) as f:
                rd=pa.ipc.open_stream(f,options=pa.ipc.IpcReadOptions(included_fields=[0,3,4,5,13]))
                for k,bb in enumerate(rd):
                    for i,name in enumerate(bb['sim_id'].to_pylist()):
                        dims=[bb[c][i].as_py() for c in ('shape_t','shape_h','shape_w')]
                        t=np.frombuffer(bb['t'][i].as_buffer(),'<f8')
                        step=round(DT/np.median(np.diff(t)))
                        reason='eligible'
                        if name in used:reason='parent tracked text'
                        elif step<1 or not np.allclose(np.diff(t)*step,DT):reason='incompatible dt'
                        elif len(t[::step])<=868:reason='too short'
                        inventory.append(dict(domain=domain,file=name,shard=path.name,batch=k,row=i,
                                              dims=dims,stride=step,frames=len(t[::max(1,step)]),t0=t[0],reason=reason))
        eligible=sorted([r for r in inventory if r['domain']==domain and r['reason']=='eligible'],
                        key=lambda r:(float(r['file'].split('_')[0].split('.')[0]),r['file']))
        longer=[r for r in eligible if (r['frames']-20)//L>=5]
        pool=longer if len(longer)>=6 else eligible
        if pool:selected.extend(pool[i] for i in np.linspace(0,len(pool)-1,min(6,len(pool))).round().astype(int))
    add_reuse(dict(inventory=inventory,selected=selected,
                                    registered_before_fields=True,parent_text_names=len(used)))
    print('PIV metadata',len(inventory),'registered',len(selected),flush=True)


@torch.no_grad()
def acquire():
    lock=read_json(OUT/'freeze.json')
    assert lock['panels']==digest(OUT/'panels.json')
    native=Native(device=DEVICE);records=[];CACHE.mkdir(parents=True,exist_ok=True)
    reg=read_json(OUT/'panels.json')
    for r in reg['selected']+reg['previously_catalogued_transfer']:
        f=ROOT/r['domain']/'hf_dataset/real'/r['shard']
        with pa.memory_map(str(f)) as m:
            rd=pa.ipc.open_stream(m,options=pa.ipc.IpcReadOptions(included_fields=[0,1,2]))
            for _ in range(r['batch']+1):bb=rd.read_next_batch()
            i=r['row'];assert bb['sim_id'][i].as_py()==r['file']
            uv=np.stack([np.frombuffer(bb[ch][i].as_buffer(),'<f4').reshape(r['dims'])[::r['stride']] for ch in ('u','v')],1)
            x=F.interpolate(torch.from_numpy(uv),size=(32,64),mode='area')
        assert x.isfinite().all()
        h=[];b=[];y=[]
        for k in range((len(x)-20)//L):
            s=k*L
            ctx=x[s:s+20].transpose(0,1)[None].contiguous().to(DEVICE)
            h.append(ctx[0].cpu());path=[]
            for j in range(N):
                ctx=native(ctx);path.append(ctx[0].cpu())
            b.append(torch.stack(path))
            y.append(x[s+20:s+20+L].reshape(N,20,2,32,64).transpose(1,2).contiguous())
        name=r['domain']+'-'+r['file']
        p=CACHE/(name+'.pt');torch.save(tuple(map(torch.stack,(h,b,y))),p)
        records.append(dict(file=name,domain=r['domain'],t0=r['t0'],frames=len(x),rounds=len(h),
                            movement=float(x.diff(dim=0).double().square().mean()),sha=digest(p)))
    save_json(OUT/'long-cache.json',dict(files=records,backbone=native.provenance()))


def load():
    arrays=[[],[],[]];ids=[];prev=[];ts=[]
    for r in read_json(OUT/'long-cache.json')['files']:
        p=CACHE/(r['file']+'.pt')
        a=torch.load(p)
        for buf,val in zip(arrays,a):buf.append(val)
        for k in range(len(a[0])):
            prev.append(len(ids)-1 if k else -1)
            ids.append((r['file'],r['domain'],k*L,False));ts.append(r['t0']+(k*L+19)*DT)
    return tuple(torch.cat(x).to(DEVICE) for x in arrays),ids,torch.tensor(prev,device=DEVICE),torch.tensor(ts,device=DEVICE)

if __name__=='__main__':
    setup()
    (register if sys.argv[1]=='register' else acquire)()
