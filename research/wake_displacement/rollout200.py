"""Closed-loop 20→200. Each arm feeds back its own physical output for ten windows."""
import hashlib
import json
import h5py
import numpy as np
import pandas as pd
import torch
from flow import RAW
from state_data import OUT,dump
from geometry import ROOT,ROLES
from forecast import Forecast
from evaluate import metrics

def inputs(role):
    manifest=json.loads((OUT/'cache.json').read_text())
    files={r['file']:r['re'] for r in manifest['splits'][role]['rows']}
    rows,arrays=[],[]
    for name,re in sorted(files.items()):
        with h5py.File(RAW/name) as f:
            n=len(f['u'])
            for origin in sorted({0,n-220}):
                assert origin>=0
                a=np.stack([f[k][origin:origin+220,::2,::2] for k in ('u','v')]).astype('float32')
                assert a.shape==(2,220,32,64) and np.isfinite(a).all()
                rows.append(dict(file=name,re=re,origin=origin,sha256=hashlib.sha256(a.tobytes()).hexdigest()))
                arrays.append(a)
    return rows,torch.from_numpy(np.stack(arrays))

@torch.inference_mode()
def run(seeds):
    arms=[(a,42) for a in ('native','simple','direct','add')]
    arms.extend((a,s) for s in seeds for a in ('shift','gain'))
    folder=ROOT/'rollout200'
    folder.mkdir(exist_ok=True)
    samples,windows,frames=[],[],[]
    receipt={}
    for role in ROLES[1:]:
        rows,arr=inputs(role)
        receipt[role]=dict(rows=rows,calls={})
        for arm,seed in arms:
            engine=Forecast(arm,seed)
            count=0
            for i in range(0,len(rows),4):
                batch=arr[i:i+4].cuda()
                history=batch[:,:,:20].contiguous()
                pred,vtrace=[],[]
                for j in range(10):
                    history,v,_,calls=engine.components(history)
                    count+=calls
                    assert torch.isfinite(history).all()
                    pred.append(history)
                    vtrace.append(v)
                value=torch.cat(pred,2)
                direct_fields=torch.cat(vtrace,2)
                y=batch[:,:,20:]
                met,leads=metrics(value,y,direct_fields)
                correction=value-direct_fields
                dot=(2*(y-direct_fields)*correction).mean((1,3,4))
                energy=correction.square().mean((1,3,4))
                vals=torch.stack(list(met.values()),-1).cpu().numpy()
                leadstats=torch.stack((leads,dot,energy),-1).cpu().numpy()
                for row,stat,seq in zip(rows[i:i+4],vals,leadstats):
                    meta=dict(split=role,file=row['file'],origin=row['origin'],re=row['re'],arm=arm,seed=seed)
                    samples.append(dict(**meta,**dict(zip(met,stat)),later_mse=seq[20:,0].mean(),last_window=seq[-20:,0].mean()))
                    windows.extend(dict(**meta,window=n+1,mse=w[:,0].mean(),local_alignment=w[:,1].mean(),local_energy=w[:,2].mean())
                                   for n,w in enumerate(seq.reshape(10,20,3)))
                    frames.extend(dict(**meta,lead=n+1,mse=v[0],local_alignment=v[1],local_energy=v[2]) for n,v in enumerate(seq))
            assert count==40*len(rows)
            receipt[role]['calls'][f'{arm}_{seed}']=count
            print(role,arm,seed,count,flush=True)
    for name,data in [('origins',samples),('windows',windows),('frames',frames)]:
        pd.DataFrame(data).to_csv(folder/f'{name}.csv.gz',index=False)
    dump(folder/'protocol.json',receipt)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--seeds',type=int,nargs='+',default=[42,7,109])
    run(parser.parse_args().seeds)
