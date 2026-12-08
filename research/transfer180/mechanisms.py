"""Counterfactuals from frozen deployments, using the same physical histories and legal state."""
import json,sys,time
import numpy as np
import pandas as pd
import torch
from .registry import *

def mse(y,z):return (y.double()-z.double()).square().mean().item()

def arm(task,name,seed,trial=None):
    if trial:
        folder=CACHE/'trials'/task/trial
        score=load(folder/'measurement.json')
        assert score['name']==name
        spec=score['node']['spec'];ck=folder/str(seed)/'model.pt'
        loc=folder/str(seed)/'dev'
    else:
        row=load(HERE/'protocol/deploy.json')[task]['arms'][name]
        spec=row['spec'];ck=(HERE/row['checkpoints'][str(seed)]['path']) if 'checkpoints' in row else None
        loc=CACHE/'outer'/task/name/str(seed)
    return *build(task,spec,seed,ck),loc

@torch.no_grad()
def cancellation(name,stage,trial=None):
    rows=[]
    for seed in SEEDS:
        setup(seed);net,route,loc=arm('A',name,seed,trial)
        fields=np.memmap(loc/'fields.f32','f4','r').reshape(-1,9,2,2,20,32,64)
        native=Native()
        for i,r in enumerate(episodes(stage)):
            obs=Observations(r);base,z=[torch.from_numpy(fields[i,:,j].copy()).cuda() for j in range(2)]
            y=[obs.label(k) for k in range(9)]
            actual=[mse(y[k],z[k:k+1]) for k in range(9)]
            for cut in range(9):
                h=base[cut:cut+1];st=torch.zeros_like(h);alt=[mse(y[cut],h)]
                for j in range(cut+1,9):
                    b=native(h);c=net.delta(h,b,obs.h,st,j);pred=b+c
                    alt.append(mse(y[j],pred));h=pred if route else b;st=c
                for offset,value in enumerate(alt):
                    rows.append(dict(arm=name,seed=seed,domain=r['domain'],file=r['file'],start=r['start'],
                                     cut=cut,k=cut+offset,applied=actual[cut+offset],cancelled=value))
    return pd.DataFrame(rows)

def snapshot(net):
    if hasattr(net,'theta'):return net.theta.clone()
    if hasattr(net,'weights'):return (net.local if net.local is not None else net.weights).clone()
    if hasattr(net,'net'):return {n:v.detach().clone() for n,v in net.net.state_dict().items()}
    return None

def movement(a,b):
    if a is None:return 0.
    if not isinstance(a,dict):return (a.double().flatten()-b.double().flatten()).square().mean().sqrt().item()
    total=sum((v.double()-b[k].double()).square().sum() for k,v in a.items())
    return (total/sum(v.numel() for v in a.values())).sqrt().item()

def direction(y,b,z):
    r=y.double()-b.double();c=z.double()-b.double()
    dot=(2*r*c).mean().item();energy=c.square().mean().item()
    assert np.isclose(mse(y,b)-mse(y,z),dot-energy,rtol=1e-8,atol=1e-15)
    return dot,energy

def assign(net,snap):
    if hasattr(net,'theta'):net.theta=snap
    elif hasattr(net,'weights'):net.local=snap
    elif hasattr(net,'net'):net.net.load_state_dict(snap)

@torch.no_grad()
def transfer(name):
    rows=[]
    for seed in SEEDS:
        setup(seed);net,_,loc=arm('B',name,seed)
        active=bool(getattr(net,'adapt',False) or getattr(net,'lr',0))
        fields=np.memmap(loc/'fields.f32','f4','r').reshape(-1,9,2,2,20,32,64)
        receipts=pd.read_csv(loc/'receipts.csv.gz')
        for i,r in enumerate(episodes('outer')):
            obs=Observations(r);net.reset();h=anchor=obs.h;state=torch.zeros_like(h);mature=[]
            offline=snapshot(net) if active else None;previous=offline
            for k in range(9):
                b=torch.from_numpy(fields[i,k,0].copy()).cuda()[None]
                def predict():return b+net.delta(h,b,anchor,state,k)
                z=predict()
                assert sha(host(z).tobytes())==receipts.iloc[9*i+k].z
                before=snapshot(net) if active else None
                if active:
                    assign(net,previous);no_last=predict()
                    assign(net,offline);no_adapt=predict()
                    assign(net,before)
                else:no_last=no_adapt=z
                y=obs.label(k)
                row=dict(arm=name,seed=seed,domain=r['domain'],file=r['file'],start=r['start'],k=k,
                         issued=mse(y,z),without_last=mse(y,no_last),without_any=mse(y,no_adapt))
                row['online_drift_rms']=movement(before,offline)
                row['last_parameter_step_rms']=movement(before,previous)
                row['latest_twice_dot'],row['latest_power']=direction(y,no_last,z)
                row['cumulative_twice_dot'],row['cumulative_power']=direction(y,no_adapt,z)
                if k<8:
                    torch.cuda.synchronize();tic=time.perf_counter()
                    net.update(h,b,anchor,state,k,y,z)
                    torch.cuda.synchronize();row['isolated_update_ms']=1000*(time.perf_counter()-tic) if active else 0.
                    fitted=predict() if active else z
                    row['support_after']=mse(y,fitted)
                    row['support_twice_dot'],row['support_power']=direction(y,z,fitted)
                previous=before
                residual=y-b;h=y;state=residual
                if getattr(net,'use_prefix',False):
                    mature.extend([b,residual]);state=torch.cat([residual]+mature,dim=2)
                rows.append(row)
    return pd.DataFrame(rows)

def conflict(rows):
    frame=rows[rows.domain.isin(DOMAINS)].copy()
    frame['segment']=np.where(frame.k==frame.cut,'now','future')
    sums=(frame.groupby(['cut','segment','domain','seed','file'])[['applied','cancelled']].mean()
           .groupby(['cut','segment','domain','seed']).mean())
    gain=(100*(1-sums.applied/sums.cancelled)).unstack('segment').dropna()
    flags=[]
    for sign in (1,-1):
        hit=((sign*gain.now>1)&(sign*gain.future< -1)).groupby(['cut','domain']).sum().ge(2).groupby('cut').sum()
        flags.extend(hit[hit>=2].index.tolist())
    return sorted(set(flags))

if __name__=='__main__':
    if sys.argv[1]=='dev':
        _,_,name,head=sys.argv
        rows=cancellation(name,'dev',head)
        path=CACHE/'interventions';path.mkdir(parents=True,exist_ok=True)
        rows.to_csv(path/(name+'.csv.gz'),index=False)
        print(json.dumps(dict(name=name,replicated_conflict=conflict(rows))))
    else:
        lock=load(HERE/'protocol/deploy.json');part=sys.argv[1]
        if part=='A':
            names=[n for n,r in lock['A']['arms'].items() if r['spec']['family']=='closed']
            seen={};tables=[]
            for n in names:
                ck=lock['A']['arms'][n]['checkpoints']
                key=tuple(sha(torch.load(HERE/ck[str(seed)]['path'],map_location='cpu')['weights'].contiguous().numpy().tobytes()) for seed in SEEDS)
                if key not in seen:seen[key]=cancellation(n,'outer')
                tables.append(seen[key].assign(arm=n,checkpoint_equivalent_to=seen[key].arm.iloc[0]))
            result=pd.concat(tables)
            file='cancellation.csv.gz'
        else:
            result=pd.concat([transfer(n) for n in lock['B']['arms']])
            file='update-transfer.csv.gz'
        result.to_csv(RESULTS/part/file,index=False)
