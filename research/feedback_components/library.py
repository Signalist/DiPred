"""Predetermine paired, physically registered donors; keep assessment and reference roles disjoint."""
from pathlib import Path
import hashlib,sys
import h5py
import numpy as np
import pyarrow as pa
import torch
from torch.nn import functional as F
from research.window_transfer.panels import ROOT
from research.residual_mechanism.panels import RAW
from research.structured_residual.core import Native
from .common import *


def condition(name):
    a=list(map(float,Path(name).stem.split('_')))
    return a[0],a[1] if len(a)>1 else 0.


def meta(group,name,xy,**fields):
    re,param=condition(name)
    grid=np.ascontiguousarray(xy,dtype='<f8')
    return dict(group=group,file=name,re=re,param=param,grid=hashlib.sha256(grid.tobytes()).hexdigest(),
                bounds=[[float(ch.min()),float(ch.max())] for ch in grid],**fields)


def register():
    inventory={};targets={};assign={}
    for role in ('fit','assessment'):
        for r in w.data.files(role):
            name=r['file']
            with h5py.File(RAW/name) as f:
                xy=np.stack([np.asarray(f[c])[::2,::2] for c in ('x','y')])
            m=meta('historical',name,xy,source=role,t0=r['t0'])
            inventory['historical',name]=m
            if role=='assessment':targets[name]=m
    selected={'foil':{r['file'][5:] for r in w.data.files('external')}}
    existing=w.read_json(w.OUT/'long-cache.json')['files']+w.read_json(age.OUT/'expanded.json')['files']
    for dom in ('cylinder','controlled_cylinder'):
        selected[dom]={r['file'][len(dom)+1:] for r in existing if r['domain']==dom}
    for dom,assessed in selected.items():
        for path in sorted((ROOT/dom/'hf_dataset/real').glob('*.arrow')):
            with pa.memory_map(str(path)) as m:
                rd=pa.ipc.open_stream(m,options=pa.ipc.IpcReadOptions(included_fields=[0,3,4,5,7,8,9,10,11,12,13]))
                for bi,bb in enumerate(rd):
                    for j,name in enumerate(bb['sim_id'].to_pylist()):
                        dims=[bb[c][j].as_py() for c in ('shape_t','shape_h','shape_w')]
                        xy=np.stack([np.frombuffer(bb[c][j].as_buffer(),'<f8').reshape(dims[1:]) for c in ('x','y')])
                        xy=F.interpolate(torch.from_numpy(xy)[None],size=(32,64),mode='area')[0].numpy()
                        t=np.frombuffer(bb['t'][j].as_buffer(),'<f8')
                        stride=round(w.DT/np.median(np.diff(t)))
                        if stride<1 or not np.allclose(np.diff(t)*stride,w.DT) or len(t[::stride])<620:continue
                        row=meta(dom,name,xy,source='assessment' if name in assessed else 'reference',dims=dims,t0=t[0],
                                 stride=stride,shard=path.name,row=j,batch=bi)
                        inventory[dom,name]=row
                        if name in assessed:targets[dom+'-'+name]=row
    for name,m in targets.items():
        pool=[r for r in inventory.values() if r['group']==m['group'] and r['source']!='assessment']
        def rank(r):
            return (r['grid']!=m['grid'],abs(r['param']-m['param']),abs(np.log(r['re']/m['re'])),r['file'])
        donor=min(pool,key=rank)
        assign[name]=dict(target=m,donor=donor,grid_exact=donor['grid']==m['grid'],
                       param_delta=donor['param']-m['param'],log_re_ratio=float(np.log(donor['re']/m['re'])))
    assert len(assign)==56
    keep={(v['donor']['group'],v['donor']['file']) for v in assign.values()}
    rows=[r for k,r in inventory.items() if k in keep or r['source']=='fit']
    w.save_json(OUT/'registry.json',dict(parent=w.read_json(HERE/'protocol.json')['parent'],pairs=assign,library=rows,
                 counts={g:sum(k[0]==g for k in inventory) for g in ['historical']+list(selected)},
                 coordinate_convention='physical x/y decoded float64, historical stride2, Arrow area average to 32x64; exact SHA'))
    print('reference files',len(rows),'targets',len(assign),'identical grids',sum(v['grid_exact'] for v in assign.values()),flush=True)


@torch.no_grad()
def acquire():
    lock=w.read_json(OUT/'freeze.json')
    assert lock['registry']==w.digest(OUT/'registry.json')
    rows=w.read_json(OUT/'registry.json')['library'];native=Native(device=w.DEVICE)
    folder=CACHE/'reference';folder.mkdir(exist_ok=True,parents=True);records=[]
    (_,fit_b,fit_y),ids,_,ts=stream('fit')
    for r in rows:
        dom,name=r['group'],r['file']
        if dom=='historical':
            ix=[i for i,x in enumerate(ids) if x[0]==name]
            b=fit_b[ix][:3].cpu();m=mean((fit_y[ix][:3]-fit_b[ix][:3])).cpu()
        else:
            with pa.memory_map(str(ROOT/dom/'hf_dataset/real'/r['shard'])) as mapping:
                rd=pa.ipc.open_stream(mapping,options=pa.ipc.IpcReadOptions(included_fields=[0,1,2]))
                for _ in range(r['batch']+1):bb=rd.read_next_batch()
                i=r['row'];assert bb['sim_id'][i].as_py()==name
                uv=np.stack([np.frombuffer(bb[c][i].as_buffer(),'<f4').reshape(r['dims'])[::r['stride']][:620] for c in ('u','v')],1)
                x=F.interpolate(torch.from_numpy(uv),size=(32,64),mode='area')
            bs=[];ms=[]
            for s in (0,200,400):
                ctx=x[s:s+20].transpose(0,1)[None].contiguous().to(w.DEVICE);seq=[]
                for _ in range(10):
                    ctx=native(ctx);seq.append(ctx)
                raw=torch.stack(seq,1);y=w.blocked(x[s+20:s+220].transpose(0,1)[None].to(w.DEVICE))
                bs.append(raw[0].cpu());ms.append(mean(y-raw)[0].cpu())
            b=torch.stack(bs);m=torch.stack(ms)
        assert len(b)>0
        if (dom,name) in {(v['donor']['group'],v['donor']['file']) for v in w.read_json(OUT/'registry.json')['pairs'].values()}:
            assert len(b)>=3
        p=folder/(dom+'-'+name+'.pt');torch.save((b,m),p)
        records.append(dict(group=dom,file=name,sha=w.digest(p),path=p.name))
    w.save_json(OUT/'library.json',dict(files=records,registry=w.digest(OUT/'registry.json'),backbone=native.provenance()))
    print('acquired',len(records),flush=True)


class Library:
    def __init__(self):
        self.registry=w.read_json(OUT/'registry.json')['pairs']
        self.data={};self.common={}
        for r in w.read_json(OUT/'library.json')['files']:
            p=CACHE/'reference'/r['path'];assert w.digest(p)==r['sha']
            self.data[r['group'],r['file']]=torch.load(p)
        for g in {v[0] for v in self.data}:
            items=[v for key,v in self.data.items() if key[0]==g]
            self.common[g]=tuple(torch.stack([
                torch.stack([v[j][k] for v in items if len(v[j])>k]).mean(0) for k in range(3)
            ]) for j in (0,1))
    def pair(self,file,k,kind,device):
        donor=self.registry[file]['donor'];group=donor['group']
        if kind=='matched':pair=self.data[group,donor['file']]
        else:pair=self.common['historical' if kind=='trainPublic' else group]
        return tuple(x[k-1:k].to(device) for x in pair)


if __name__=='__main__':
    if sys.argv[1]=='register':register()
    else:w.setup();acquire()
