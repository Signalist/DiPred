"""Register fresh files and access the frozen Open streams."""
import sys
import pyarrow as pa
from torch.nn import functional as F
from research.structured_residual.core import Native
from research.window_transfer.panels import ROOT
from research.feedback_components.library import condition
from research.identified_state import core as old
from research.identified_state.panels import stream as parent_stream
from research.identified_state.core import w,SEEDS,SCALE,fc,BANDS,History,feature,predict_increment
from pathlib import Path
import torch
import pandas as pd
import numpy as np

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
CACHE=old.CACHE.parent/'output-calibration'
OLD=old.ROLES
ROLES=('selection',)+OLD+('final',)
BASE=('Native','C0','always','map','linear','cosa','cross','hold')
DOMAINS=('cylinder','controlled_cylinder')


def register():
    registry=w.read_json(old.OUT/'registry.json');prev=w.read_json(fc.OUT/'registry.json')
    used={(r['group'],r['file']) for r in prev['library']}|{(r['target']['group'],r['target']['file']) for r in registry['pairs'].values()}
    inv=w.read_json(w.OUT/'panels.json')['inventory'];selected=[];available={}
    for dom in DOMAINS:
        pool=sorted((r for r in inv if r['domain']==dom and r['frames']>=820 and (dom,r['file']) not in used),key=lambda r:(condition(r['file']),r['file']))
        available[dom]=len(pool)
        selected.extend(pool[i] for i in np.linspace(0,len(pool)-1,12).round().astype(int))
    assert len({(r['domain'],r['file']) for r in selected})==24
    w.save_json(OUT/'register.json',dict(protocol=w.digest(HERE/'protocol.json'),parent=w.digest(old.OUT/'registry.json'),available=available,selected=selected))
    print('registered',available,flush=True)


def acquire():
    assert w.read_json(OUT/'freeze.json')['register']==w.digest(OUT/'register.json')
    if (OUT/'fresh.json').exists():
        for r in w.read_json(OUT/'fresh.json'):
            assert w.digest(CACHE/'fresh'/(r['file']+'.pt'))==r['sha']
        return
    nat=Native(device=w.DEVICE);folder=CACHE/'fresh';folder.mkdir(parents=True,exist_ok=True);rows=[]
    for r in w.read_json(OUT/'register.json')['selected']:
        with pa.memory_map(str(ROOT/r['domain']/'hf_dataset/real'/r['shard'])) as m:
            rd=pa.ipc.open_stream(m,options=pa.ipc.IpcReadOptions(included_fields=[0,1,2,13]))
            for _ in range(r['batch']+1):bb=rd.read_next_batch()
            j=r['row'];assert bb['sim_id'][j].as_py()==r['file']
            t=np.frombuffer(bb['t'][j].as_buffer(),'<f8')[::r['stride']][:820];assert np.allclose(np.diff(t),.02) and abs(t[0]-r['t0'])<1e-6
            uv=np.stack([np.frombuffer(bb[c][j].as_buffer(),'<f4').reshape(r['dims'])[::r['stride']][:820] for c in ('u','v')],1)
            x=F.interpolate(torch.from_numpy(uv),size=(32,64),mode='area')
        h=[];b=[];y=[]
        with torch.no_grad():
            for k in range(4):
                n=200*k;hh=x[n:n+20].transpose(0,1).contiguous();z=hh[None].to(w.DEVICE);path=[]
                for _ in range(10):z=nat(z);path.append(z[0].cpu())
                h.append(hh);b.append(torch.stack(path));y.append(w.blocked(x[n+20:n+220].transpose(0,1)[None])[0].contiguous())
        name=r['domain']+'-'+r['file'];p=folder/(name+'.pt');torch.save(tuple(map(torch.stack,[h,b,y])),p)
        rows.append(dict(file=name,group=r['domain'],t0=r['t0'],sha=w.digest(p),H0=w.array_hash(h[0])))
    w.save_json(OUT/'fresh.json',rows);print('acquired',len(rows),flush=True)


def stream(role):
    if role!='final':return parent_stream(role)
    seq=[[],[],[]];ids=[];prev=[];times=[]
    for row in w.read_json(OUT/'fresh.json'):
        p=CACHE/'fresh'/(row['file']+'.pt');assert w.digest(p)==row['sha']
        for l,v in zip(seq,torch.load(p)):l.append(v)
        for k in range(4):
            prev.append(len(ids)-1 if k else -1);ids.append((row['file'],row['group'],200*k,False));times.append(row['t0']+(.02*(19+200*k)))
    return tuple(torch.cat(l).to(w.DEVICE) for l in seq),ids,prev,torch.tensor(times)


def publish_field(temp,final):
    # A replay can restore missing scores without replacing an already issued physical field.
    if final.exists():
        if w.digest(temp)!=w.digest(final):
            raise RuntimeError('Replay differs from the archived forecast: '+str(final))
        temp.unlink()
    else:temp.replace(final)


def metric_group(role,group):
    return role+'_'+group if role in ('long','expanded','confirm','final') else role


def snap(role,name,k):
    root=old.CACHE if role in OLD else CACHE
    return root/'conditions'/role/name/(str(k)+'.npz')


def paths(role,name,seed):
    folder=old.OUT/'scores' if role in OLD else OUT/'base'
    local=old.CACHE/'issued' if role in OLD else CACHE/'base'
    return folder/role/str(seed)/(name+'.csv.gz'),local/role/str(seed)/(name+'.f32')


if __name__=='__main__':
    if sys.argv[1]=='register':register()
    else:w.setup();acquire()
