"""Register eligible measured foil records by metadata; keep this domain separate."""
import sys,json,subprocess,time
import numpy as np
import torch
import pyarrow as pa
from torch.nn import functional as F
from research.residual_mechanism import panels
from .data import HERE,OUT,CFG,CACHE,files,read_json,save_json,array_hash,digest,origins,Native,DEVICE,setup


def register():
    previous=read_json(HERE.parent/'residual_mechanism/results/panels.json')
    excluded={r['file'] for r in previous['foil']}
    excluded.update(r['file'] for r in read_json(HERE.parent/'history_defect/results/registration.json')['rows'])
    for name in previous['exclusion_sources']:
        obj=json.loads(subprocess.check_output(['git','show',panels.CFG['corr']+':Corrector-no-gt/'+name]))
        if 'cohorts' in obj:obj=obj['cohorts']['foil']
        else:obj=next(obj[k] for k in ('new_foil','records','rows','cases') if k in obj)
        excluded.update(r['file'] for r in obj)
    manifest=read_json(HERE.parents[1]/'metadata/manifest.json')['files']
    conditions={(round(float(r['re'])),float(r['aoa'])) for rs in manifest.values() for r in rs}
    registered=[];inventory=[]
    for p in sorted(panels.FOIL.glob('*.arrow')):
        with pa.memory_map(str(p)) as mem:
            reader=pa.ipc.open_stream(mem,options=pa.ipc.IpcReadOptions(included_fields=[0,3,4,5,13]))
            for j,bb in enumerate(reader):
                for i,name in enumerate(bb['sim_id'].to_pylist()):
                    re,angle=map(float,name[:-3].split('_'))
                    dims=[bb[k][i].as_py() for k in ('shape_t','shape_h','shape_w')]
                    t=np.frombuffer(bb['t'][i].as_buffer(),'<f8')
                    dt=np.diff(t);stride=round(.02/np.median(dt))
                    why='eligible'
                    if name in excluded:why='previous release'
                    elif (round(re),angle) in conditions:why='matching source condition'
                    elif stride<1 or not np.allclose(dt*stride,.02) or len(t[::stride])<620:why='time grid'
                    inventory.append(dict(file=name,reason=why))
                    if why=='eligible':registered.append(dict(name=name,re=re,angle=angle,dims=dims,stride=stride,source=p.name,batch=j,i=i,t0=t[0]))
    save_json(OUT/'external-registration.json',dict(rows=registered,inventory=inventory))
    print('external registration',len(inventory),len(registered),flush=True)


@torch.inference_mode()
def acquire():
    assert (OUT/'C-lock.json').exists()
    native=Native(device=DEVICE);records=[]
    for r in read_json(OUT/'external-registration.json')['rows']:
        with pa.memory_map(str(panels.FOIL/r['source'])) as mem:
            reader=pa.ipc.open_stream(mem,options=pa.ipc.IpcReadOptions(included_fields=[0,1,2]))
            for _ in range(r['batch']+1):bb=reader.read_next_batch()
            i=r['i'];assert bb['sim_id'][i].as_py()==r['name']
            arr=np.stack([np.frombuffer(bb[c][i].as_buffer(),'<f4').reshape(r['dims'])[::r['stride']] for c in ('u','v')],1)
        v=F.interpolate(torch.from_numpy(arr),size=(32,64),mode='area')
        n=len(v)//20;x=v[:n*20].reshape(n,20,2,32,64).transpose(1,2).contiguous();lengths={}
        for l in CFG['lengths']:
            for k in origins(n,l):lengths[k]=max(l//20,lengths.get(k,0))
        paths={k:[] for k in lengths}
        for j in range(max(lengths.values())):
            ids=[k for k in lengths if j<lengths[k]]
            for g in np.array_split(ids,(len(ids)+7)//8):
                b=native(torch.stack([x[k] if not j else paths[k][-1] for k in g]).to(DEVICE)).cpu()
                for k,u in zip(g,b):paths[k].append(u)
        paths={k:torch.stack(u) for k,u in paths.items()};name='foil-'+r['name']
        p=CACHE/(name+'.pt');torch.save((x,paths),p)
        records.append(dict(file=name,group=str(r['re']),blocks=n,frames=len(v),t0=r['t0'],sha=digest(p),fingerprint=array_hash(x[:10]),
          origins=[dict(k=k,h=array_hash(x[k]),b=array_hash(u),length=len(u)*20,dt=.02,issue=r['t0']+(k*20+19)*.02) for k,u in paths.items()]))
    save_json(OUT/'external-cache.json',dict(files=records,native=native.provenance()))


@torch.inference_mode()
def extend_streams():
    """Extend missing external stream prefixes without changing any A forecast."""
    assert (OUT/'C-lock.json').exists()
    dst=CACHE/'external-stream';dst.mkdir(exist_ok=True)
    native=Native(device=DEVICE);receipts=[]
    for r in files('external'):
        x,paths=torch.load(CACHE/(r['file']+'.pt'))
        needs={}
        for l in read_json(OUT/'selection.json')['C']:
            for k in origins(len(x),l,True):
                needs[k]=max(needs.get(k,0),l//20)
        extended={}
        for k,n in needs.items():
            seq=list(paths[k])
            if len(seq)>=n:continue
            for j in range(len(seq),n):
                seq.append(native(seq[-1][None].to(DEVICE))[0].cpu())
            extended[k]=torch.stack(seq)
            assert torch.equal(extended[k][:len(paths[k])],paths[k])
        p=dst/(r['file']+'.pt');torch.save(extended,p)
        receipts.append(dict(file=r['file'],sha=digest(p),parent=r['sha'],origins=[
            dict(k=k,h=array_hash(x[k]),b=array_hash(b),length=len(b)*20) for k,b in extended.items()]))
    save_json(OUT/'external-stream.json',dict(files=receipts))


if __name__=='__main__':
    setup();{'register':register,'acquire':acquire,'streams':extend_streams}[sys.argv[1]]()
