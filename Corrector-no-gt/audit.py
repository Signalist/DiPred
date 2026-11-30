"""Protocol, geometry, native identity, and independent checks on rollout indexing."""
import inspect
import json

import h5py
import numpy as np
import torch

from flow import (CHECKPOINT,PROTOCOL,RAW,RESULTS,ROOT,SOURCE,Native,blocks,cases,fields,
                  records,sha,table,zero)


def audit():
    native=Native()
    metadata=json.loads(PROTOCOL.read_text())['records']
    ids=[{v['file'] for v in metadata[s]} for s in ('train','development','test')]
    groups=[{v['group'] for v in metadata[s]} for s in ('train','development','test')]
    assert all(not sets[i]&sets[j] for sets in (ids,groups) for i in range(3) for j in range(i))
    geo=[]
    for split in ['train','development']:
        for row in records(split):
            with h5py.File(RAW/row['file']) as fd:
                x,y=fd['x'][::2,::2],fd['y'][::2,::2]
                dt=np.diff(fd['t'][:])
                dx=np.diff(x,axis=1)
                dy=np.diff(y,axis=0)
                assert max(np.abs(np.diff(x,axis=0)).max(),np.abs(np.diff(y,axis=1)).max())<1e-9
                assert np.allclose(dx,dx[0,0]) and np.allclose(dy,dy[0,0]) and (dt>0).all()
                geo.append(dict(split=split,file=row['file'],re=row['re'],aoa=row['aoa'],dt=float(np.median(dt)),
                          dt_min=float(dt.min()),dt_max=float(dt.max()),dx=float(dx[0,0]),dy=float(dy[0,0]),
                          width=float(x.max()-x.min()),height=float(y.max()-y.min()),nx=x.shape[1],ny=y.shape[0],
                          units=','.join(str(fd[k].attrs.get('units','unspecified')) for k in ['t','u','x'])))
    table(RESULTS/'geometry.csv',geo)
    data=cases('development',[400],400)[:1]
    x=fields(data,0,20)
    prior=SOURCE/'.cache/corrector_simple_baseline'
    rec=json.loads((prior/'development.json').read_text())
    n=next(i for i,r in enumerate(rec['identity']['cases']) if r['file']==data[0]['file'] and r['start']==400)
    old=torch.load(prior/'development.pt',map_location='cuda')[n:n+1]
    new=native(x)
    err=(new-old).abs().max().item()
    assert err<2e-5,(err,(new-old).square().mean())
    errors={}
    for stride in [5,10,20]:
        calls=[]
        def correction(i,h,b,t):
            calls.append((i.clone(),h.clone(),b.clone()))
            return .001*torch.sin(b*10+t)
        path=list(blocks(native,x,40,stride,correction))
        state=x.clone()
        for (t,h,b,q),(initial,used,base) in zip(path,calls):
            assert torch.equal(initial,x) and torch.equal(state,used) and torch.equal(h,state)
            assert torch.equal(base,native(state)[:,:,:stride])
            state=torch.cat((state[:,:,stride:],q),2)
        errors[str(stride)]=len(path)
    assert list(inspect.signature(blocks).parameters)==['native','initial','horizon','stride','correct']
    a=dict(weights_sha256=sha(CHECKPOINT),protocol_sha256=sha(PROTOCOL),native_replay_file=data[0]['file'],
        single_path_max_abs_difference=err,history_checked_blocks=errors,frozen=not any(p.requires_grad for p in native.net.parameters()),
        counts=[len(z) for z in ids],groups_disjoint=True,temporal_stride=1,
        training_cases={str(starts):len(cases('train',starts,200)) for starts in ([20,240],[20,100,200,260])},
        torch=torch.__version__,gpu=torch.cuda.get_device_name(),tested_future_source='development only')
    (RESULTS/'protocol_audit.json').write_text(json.dumps(a,indent=2)+'\n')
    print(a)


if __name__=='__main__':
    with torch.no_grad():
        audit()
