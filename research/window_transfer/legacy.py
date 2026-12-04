"""Replay the previous published issue logs and recompute physical scores."""
import pandas as pd
import torch
from research.horizon_scale.evaluate import basepath
from research.horizon_scale.online import Stream
from .common import *


def run():
    rows=[]
    for l in (20,200,600):
        (h,b,y),ids,_=data.get('assessment',l)
        for seed in SEEDS:
            m=restore(basepath(l,'direct')/str(seed))
            log=pd.read_csv(data.OUT/'open/assessment'/str(l)/'direct'/(str(seed)+'.csv.gz'))
            with torch.no_grad():
                for i in range(0,len(b),8):
                    z=b[i:i+8]+old_delta(m,h[i:i+8],b[i:i+8])
                    for j,p in enumerate(z):
                        q=i+j
                        assert gpu_hash(p)==log.iloc[q].issued
                        for key,v in [('direct',p),('native',b[q])]:
                            rows.append(dict(suite='open',L=l,file=ids[q][0],start=ids[q][2],arm=key,seed=seed,
                                             mse=float((v.double()-y[q]).square().mean())))
    (h,b,y),ids,prev,t=stream('assessment')
    for seed in SEEDS:
        for arm,adapt,zero in [('direct0',False,False),('direct0',True,False),('direct1',False,False),
                              ('direct1',False,True),('direct1',True,False),('single1',False,False),
                              ('single1',True,False),('dy1',False,False),('dy1',True,False)]:
            net=old_model(arm,seed).requires_grad_(True)
            session=Stream(net,arm.endswith('1'),.00001 if adapt else 0,zero_residual=zero)
            tag=arm+('A1' if adapt else 'A0')
            root=data.OUT/'online'/('zero-residual' if zero else 'assessment')/'200'/tag
            p=root/(str(seed)+'.csv.gz')
            ref=pd.read_csv(p) if p.exists() else None
            for i,(name,_,start,_) in enumerate(ids):
                if not start:session.reset()
                z=session.predict(h[i:i+1],b[i:i+1])
                if ref is not None:assert gpu_hash(z[0])==ref.iloc[i].issued
                err=(flat(z).double()-flat(y[i:i+1])).square()
                for lo,hi in [(1,20),(21,40),(41,100),(101,200),(1,200)]:
                    rows.append(dict(suite='online',L=200,file=name,start=start,arm=tag+('-zero' if zero else ''),seed=seed,
                                     lo=lo,hi=hi,mse=float(err[:,:,lo-1:hi].mean()),
                                     base=float((flat(b[i:i+1])[:,:,lo-1:hi].double()-flat(y[i:i+1])[:,:,lo-1:hi]).square().mean()),
                                     archived_hash_match=ref is not None))
                session.reveal(y[i:i+1])
    t=pd.DataFrame(rows);t.to_csv(OUT/'legacy-replay.csv.gz',index=False)
    print('recomputed',len(t),'score rows',flush=True)

if __name__=='__main__':setup();run()
