"""Register new files using metadata; decode only after validation freezes the methods."""
import sys
import pyarrow as pa
from torch.nn import functional as F
from research.structured_residual.core import Native
from research.window_transfer.panels import ROOT
from research.feedback_components.library import meta,condition
from .core import *


def register():
    prior=w.read_json(fc.OUT/'registry.json');pairs=prior['pairs'].copy()
    old={(x['group'],x['file']) for x in prior['library']}|{(v['target']['group'],v['target']['file']) for v in pairs.values()}
    catalog=w.read_json(w.OUT/'panels.json')['inventory']
    new=[]
    for dom in ('cylinder','controlled_cylinder'):
        pool=sorted((r for r in catalog if r['domain']==dom and (dom,r['file']) not in old and r['frames']>=820),
                    key=lambda r:(condition(r['file']),r['file']))
        for ix in np.linspace(0,len(pool)-1,8).round().astype(int):
            r=pool[ix];name=r['file']
            with pa.memory_map(str(ROOT/dom/'hf_dataset/real'/r['shard'])) as m:
                reader=pa.ipc.open_stream(m,options=pa.ipc.IpcReadOptions(included_fields=[0,7,10,13]))
                for _ in range(r['batch']+1):bb=reader.read_next_batch()
                j=r['row'];assert bb['sim_id'][j].as_py()==name
                xy=np.stack([np.frombuffer(bb[c][j].as_buffer(),'<f8').reshape(r['dims'][1:]) for c in ('x','y')])
                xy=F.interpolate(torch.from_numpy(xy)[None],size=(32,64),mode='area')[0].numpy()
                t=np.frombuffer(bb['t'][j].as_buffer(),'<f8')[::r['stride']]
                assert np.allclose(np.diff(t),.02) and len(t)==r['frames']
            target=meta(dom,name,xy,source='confirm',**{k:r[k] for k in ('t0','stride','shard','batch','row','dims')})
            donors=[v for v in prior['library'] if v['group']==dom]
            donor=min(donors,key=lambda v:(v['grid']!=target['grid'],abs(v['param']-target['param']),abs(np.log(v['re']/target['re'])),v['file']))
            pairs[dom+'-'+name]=dict(target=target,donor=donor,grid_exact=donor['grid']==target['grid'],
                  param_delta=donor['param']-target['param'],log_re_ratio=float(np.log(donor['re']/target['re'])))
            new.append(target)
    assert len(new)==16 and len(pairs)==72
    w.save_json(OUT/'registry.json',dict(new=new,pairs=pairs,parent_registry=w.digest(fc.OUT/'registry.json'),
                 protocol=w.digest(HERE/'protocol.json'),new_to_series=True))
    print('registered',len(new),flush=True)


@torch.no_grad()
def acquire():
    lock=w.read_json(OUT/'freeze.json');assert lock['registry']==w.digest(OUT/'registry.json')
    reg=w.read_json(OUT/'registry.json');native=Native(device=w.DEVICE);manifest={}
    donors={(p['donor']['group'],p['donor']['file']):p['donor'] for p in reg['pairs'].values() if p['donor']['group']!='historical'}
    for category,rows,rounds in [('confirm',reg['new'],4),('donor',list(donors.values()),3)]:
        folder=CACHE/category;folder.mkdir(parents=True,exist_ok=True);manifest[category]=[]
        for r in rows:
            with pa.memory_map(str(ROOT/r['group']/'hf_dataset/real'/r['shard'])) as m:
                reader=pa.ipc.open_stream(m,options=pa.ipc.IpcReadOptions(included_fields=[0,1,2]))
                for _ in range(r['batch']+1):bb=reader.read_next_batch()
                j=r['row'];assert bb['sim_id'][j].as_py()==r['file']
                uv=np.stack([np.frombuffer(bb[c][j].as_buffer(),'<f4').reshape(r['dims'])[::r['stride']][:20+rounds*200] for c in ('u','v')],1)
                x=F.interpolate(torch.from_numpy(uv),size=(32,64),mode='area')
            h=[];b=[];y=[]
            for k in range(rounds):
                s=k*200;hh=x[s:s+20].transpose(0,1).contiguous()
                path=[];ctx=hh[None].to(w.DEVICE)
                for _ in range(10):ctx=native(ctx);path.append(ctx[0].cpu())
                h.append(hh);b.append(torch.stack(path));y.append(w.blocked(x[s+20:s+220].transpose(0,1)[None])[0].contiguous())
            n=r['group']+'-'+r['file'];p=folder/(n+'.pt');torch.save(tuple(map(torch.stack,(h,b,y))),p)
            manifest[category].append(dict(file=n,group=r['group'],t0=r['t0'],rounds=rounds,sha=w.digest(p),movement=float(x.diff(dim=0).square().mean())))
    w.save_json(OUT/'inputs.json',manifest);print('fresh inputs',len(donors),flush=True)


def stream(role):
    if role not in ('confirm','donor'):return fc.stream(role)
    data=[[],[],[]];ids=[];prev=[];clock=[]
    for r in w.read_json(OUT/'inputs.json')[role]:
        p=CACHE/role/(r['file']+'.pt');assert w.digest(p)==r['sha']
        for seq,v in zip(data,torch.load(p)):seq.append(v)
        for k in range(r['rounds']):
            prev.append(len(ids)-1 if k else -1);ids.append((r['file'],r['group'],200*k,False))
            clock.append(r['t0']+(200*k+19)*.02)
    return tuple(torch.cat(x).to(w.DEVICE) for x in data),ids,torch.tensor(prev,device=w.DEVICE),torch.tensor(clock,device=w.DEVICE)


if __name__=='__main__':
    if sys.argv[1]=='register':register()
    else:w.setup();acquire()
