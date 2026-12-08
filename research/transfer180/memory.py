"""Separate true-history refresh from prefix information and online parameter change."""
import sys,time
import numpy as np
import pandas as pd
from .online import *
from .summarize import paired

@torch.no_grad()
def train_masked():
    for seed in SEEDS:
        setup(seed);t=time.perf_counter()
        g,r,_=records(seed,'train');weight=sample_weights('train')
        avg=(g*weight[:,None,None,None,None,None]).mean((0,1))
        rhs=(r*weight[:,None,None,None,None]).mean((0,1))
        # Same absolute training ridge as the full offline calibration, same pixel and label panel.
        ridge=.015*avg.diagonal(dim1=-2,dim2=-1).mean().clamp_min(1e-5)
        cold=torch.linalg.solve(avg[:,:,:3,:3]+ridge*torch.eye(3,device='cuda'),rhs[:,:,:3,None]).squeeze(-1)
        folder=RESULTS/'memory-control'/str(seed);folder.mkdir(parents=True,exist_ok=True)
        torch.save(dict(theta=cold.cpu()),folder/'model.pt')
        save(folder/'fit.json',dict(seed=seed,weight=digest(folder/'model.pt'),seconds=time.perf_counter()-t,
                                    train_blocks=324,shared_projection=True,ridge=ridge.item()))

@torch.no_grad()
def test():
    rows=[]
    for seed in SEEDS:
        setup(seed)
        obj=Online(seed,'frozen');folder=RESULTS/'memory-control'/str(seed)
        assert digest(folder/'model.pt')==load(folder/'fit.json')['weight']
        cold=torch.load(folder/'model.pt',map_location='cuda')['theta']
        loc=CACHE/'outer/B/readout_frozen'/str(seed)
        rc=pd.read_csv(loc/'receipts.csv.gz')
        fields=np.memmap(loc/'fields.f32','f4','r').reshape(-1,9,2,2,20,32,64)
        for i,row in enumerate(episodes('outer')):
            obs=Observations(row);h=a=obs.h;state=torch.zeros_like(h);mature=[]
            for k in range(9):
                b=torch.from_numpy(fields[i,k,0].copy()).cuda()[None]
                z=b+obj.delta(h,b,a,state,k)
                assert sha(host(z).tobytes())==rc.iloc[9*i+k].z
                p,x=features(obj.patch,h,b,a,state,k)
                def predict(t):return p+UNIT*(x[:,:,:,:3]*t.unsqueeze(-1)).sum(-2).reshape_as(b)
                mask=predict(obj.base[:,:,:3]);refit=predict(cold)
                y=obs.label(k);errors={key:float((y.double()-v.double()).square().mean()) for key,v in
                    [('full',z),('mask_existing',mask),('without_prefix_refit',refit),('patch',p)]}
                rows.append(dict(domain=row['domain'],file=row['file'],start=row['start'],seed=seed,k=k,**errors))
                res=y-b;h=y;mature.extend([b,res]);state=torch.cat([res]+mature,dim=2)
    data=pd.DataFrame(rows);data.to_csv(RESULTS/'B/memory-control.csv.gz',index=False);out=[]
    for key,part in [('all',data),('cold',data[data.k==0]),('post',data[data.k>0])]:
        files=part.groupby(['domain','file','start','seed'])[['full','mask_existing','without_prefix_refit','patch']].mean().groupby(['domain','file']).mean()
        for ref in ['mask_existing','without_prefix_refit','patch']:
            out.extend([dict(segment=key,reference=ref,**v) for v in paired(files,'full',ref)])
    pd.DataFrame(out).to_csv(RESULTS/'B/memory-summary.csv',index=False)

if __name__=='__main__':train_masked() if sys.argv[1]=='train' else test()

