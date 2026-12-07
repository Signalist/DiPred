"""Replay the already issued B archives to separate support fit from next-block transfer."""
import numpy as np
import pandas as pd
import torch
from ..eval_protocol.engine import episodes, host, setup
from ..paths import CACHE, HERE, load, sha
from ..release.outer import install,sealed_model
from ..train import SEEDS


def mse(y,z):
    return float((y.double()-z.double()).square().mean())


@torch.no_grad()
def main():
    res=HERE/'results';lock=load(res/'outer-lock.json')['B'];logs=[]
    for name,row in lock['arms'].items():
        if not name.startswith('B') or not row['config'].get('adapt'):continue
        install('B',row)
        for seed in SEEDS:
            setup(seed)
            model=sealed_model('B',row['config'],seed,res/'checkpoints'/row['checkpoints'][str(seed)])
            folder=CACHE/'outer/B'/name/str(seed)
            actual=np.memmap(folder/'fields.f32','f4','r').reshape(-1,2,2,20,32,64)
            receipts=pd.read_csv(folder/'receipts.csv.gz')
            for i,r in enumerate(episodes('outer')):
                obs=CACHE/'observations'/r['initial'];anchor=torch.from_numpy(np.load(obs/'initial.npy')).cuda()
                h=anchor;state=torch.zeros_like(h);mature=[];model.reset();before_update=None
                for k in range(9):
                    pos=i*9+k;rec=receipts.iloc[pos]
                    b=torch.from_numpy(actual[pos,0].copy()).cuda()[None]
                    z=b+model.delta(h,b,anchor,state,k)
                    assert sha(host(h).tobytes())==rec.h and sha(host(z).tobytes())==rec.z
                    y=torch.from_numpy(np.load(obs/f'y{k}.npy')).cuda()
                    record=dict(arm=name,seed=seed,domain=r['domain'],file=r['file'],start=r['start'],k=k,issued=mse(y,z))
                    if k:
                        current=model.local;model.local=before_update
                        record['without_last_update']=mse(y,b+model.delta(h,b,anchor,state,k))
                        model.local=current
                    if k<8:
                        before_update=model.local
                        model.update(h,b,anchor,state,k,y,z)
                        old=model.weights if before_update is None else before_update
                        assert not torch.equal(model.local,old)
                        record['parameters_changed']=True
                        record['same_support_after_fit']=mse(y,b+model.delta(h,b,anchor,state,k))
                    else:
                        record['parameters_changed']=False
                    h=y;residual=y-b
                    mature.extend([b,residual])
                    state=torch.cat([residual]+mature,dim=2)
                    logs.append(record)
    p=res/'B';df=pd.DataFrame(logs);df.to_csv(p/'parameter-transfer.csv.gz',index=False)
    summary=[]
    for col,mask,left,right in [('support',df.k<8,'same_support_after_fit','issued'),
                                ('next',df.k>0,'issued','without_last_update')]:
        vals=df[mask].groupby(['arm','domain','file','start','seed'])[[left,right]].mean()
        vals=vals.groupby(['arm','domain','file']).mean().groupby(['arm','domain']).mean()
        for (arm,domain),v in vals.iterrows():
            summary.append(dict(arm=arm,domain=domain,comparison=col,after=v[left],before=v[right],
                                gain=100*(1-v[left]/v[right])))
    pd.DataFrame(summary).to_csv(p/'parameter-transfer-domains.csv',index=False)


if __name__=='__main__': main()
