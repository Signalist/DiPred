import sys
import torch
import pandas as pd
from .register import HERE, RESULT, BASES, EXTRA_B, save, read
from .base import Bases
from .measure import dataset, replay, save_tables

def run(roles):
    if any(role!="selection" for role in roles) and not (HERE/"candidate-lock.json").exists():
        raise RuntimeError("Confirmation requires the candidate lock")
    provider=Bases()
    for role in roles:
        data,rows=dataset(role)
        folder=RESULT/role
        costs=[]
        for protocol in ('A','B'):
            for method in BASES+(EXTRA_B if protocol=='B' else []):
                name=protocol+'-'+method
                cost=folder/(name+'-cost.json')
                if not cost.exists():
                    with torch.no_grad():
                        bucket,elapsed=replay(provider,method,protocol,data,rows)
                    save_tables(bucket,folder,name)
                    save(cost,dict(seconds=elapsed,forecasts=len(rows)*9,seed=42))
                costs.append(dict(protocol=protocol,method=method,**read(cost)))
                print(role,name,round(read(cost)['seconds'],2),flush=True)
        pd.DataFrame(costs).to_csv(folder/'base-cost.csv',index=False)
    if 'selection' in roles:
        frames=[]
        for p in (RESULT/'selection').glob('*-blocks.csv.gz'):
            if len(p.name.split('-'))!=3:continue
            protocol,method,_=p.name.split('-')
            if method not in BASES+EXTRA_B:continue
            s=pd.read_csv(p).groupby('file').mse.mean().mean()
            frames.append((protocol,method,s))
        d=pd.DataFrame(frames,columns=['protocol','method','mse']).sort_values(['protocol','mse'])
        d.to_csv(RESULT/'source-baselines.csv',index=False)
        refs=d.groupby('protocol').first().method.to_dict()
        static=d[(d.protocol=='B') & ~d.method.isin(['P0','P1','P2','stack'])]
        refs['Bstatic']=static.iloc[0].method
        save(RESULT/'reference.json',refs)
if __name__=='__main__':
    run(sys.argv[1:] or ['selection'])
