"""Issue all forecasts to disk before the scorer opens the corresponding label."""
import os
import time
import numpy as np
import pandas as pd
import torch
from research.structured_residual.core import Native
from ..session import Session,SHAPE
from ..paths import *

def setup(seed):
    torch.manual_seed(seed);np.random.seed(seed)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    torch.set_num_threads(3)

def episodes(stage):
    return [r for r in load(PROTOCOL/'episodes.json') if r['stage']==stage]

class Observations:
    def __init__(self,r):
        self.dir=CACHE/'observations'/r['initial']
        self.hashes=load(self.dir/'hashes.json')
        a=np.load(self.dir/'initial.npy')
        assert sha(a.tobytes())==r['initial']
        self.h=torch.from_numpy(a).cuda()

    def label(self,k):
        p=self.dir/f'y{k}.npy'
        assert digest(p)==self.hashes[k]
        return torch.from_numpy(np.load(p)).cuda()

def host(x):
    return x.detach().cpu().contiguous().numpy()

def evaluate(task,stage,arm,seed,net,folder,*,writeback=True,skip=None):
    setup(seed)
    native=Native();session=Session(task,native,net,writeback,skip)
    rows=[];receipts=[];metrics=[];tic=time.perf_counter()
    predict_s=update_s=0.;calls=0
    folder.mkdir(parents=True,exist_ok=True)
    fields=folder/'fields.f32'
    with fields.open('wb') as disk:
        for episode in episodes(stage):
            obs=Observations(episode)
            dt=episode['dt'];start=episode['issue_time']-19*dt
            session.reset(obs.h,dt,start)
            archived=[]
            for k in range(9):
                hhash=sha(host(session.h).tobytes())
                torch.cuda.synchronize();t=time.perf_counter();b,z=session.predict_block()
                torch.cuda.synchronize();predict_s+=time.perf_counter()-t
                pair=np.stack([host(v)[0] for v in (b,z)])
                offset=disk.tell();disk.write(pair.tobytes());disk.flush()
                rec=dict(task=task,arm=arm,seed=seed,file=episode['file'],domain=episode['domain'],start=episode['start'],
                         k=k,h=hhash,b=sha(pair[0].tobytes()),z=sha(pair[1].tobytes()),offset=offset,
                         revealed=20*k if task=='B' else 0,issue_frame=20+20*k,
                         issue_time=start+(19+20*k)*dt)
                receipts.append(rec);archived.append(offset);calls+=1
                if task=='B':
                    truth=obs.label(k)
                    t=time.perf_counter();session.reveal(truth,last_frame=40+20*k,observed_through=start+(39+20*k)*dt)
                    torch.cuda.synchronize();update_s+=time.perf_counter()-t
            # A scorer first opens any truth here. B uses no score or metric to choose its next action.
            for k,offset in enumerate(archived):
                b,z=np.memmap(fields,'f4','r',offset=offset,shape=(2,2,20,32,64)).astype('d')
                y=host(obs.label(k))[0].astype('d')
                r=y-b;c=z-b
                raw,issued,dot,power=[v.mean((-1,-2)) for v in (r*r,(y-z)**2,2*r*c,c*c)]
                np.testing.assert_allclose(raw-issued,dot-power,rtol=1e-8,atol=1e-15)
                metrics.append(np.stack([raw,issued,dot,power],axis=-1))
                rows.append(dict(domain=episode['domain'],file=episode['file'],start=episode['start'],k=k,
                                 mse=issued.mean(),instant_base=raw.mean()))
    assert calls==native.calls==9*len(episodes(stage))
    pd.DataFrame(receipts).to_csv(folder/'receipts.csv.gz',index=False)
    pd.DataFrame(rows).to_csv(folder/'windows.csv.gz',index=False)
    np.savez_compressed(folder/'leads.npz',metrics=metrics)
    save(folder/'cost.json',dict(seconds=time.perf_counter()-tic,predict_seconds=predict_s,
                                 reveal_seconds=update_s,backbone_calls=calls,denoisers=4*calls,
                                 param_updates=8*len(episodes(stage)) if (getattr(net,'lr',0) or getattr(net,'adapt',False)) else 0))
    return means(pd.DataFrame(rows))

def means(rows):
    return rows.groupby(['domain','file','start']).mse.mean().groupby(['domain','file']).mean().groupby('domain').mean()
