import sys
import torch
import pandas as pd
from .register import HERE, RESULT, BASES, save, read
from .base import Bases
from .measure import dataset, replay, save_tables

def run(roles):
    provider=Bases()
    for role in roles:
        data,rows=dataset(role)
        folder=RESULT/role
        costs=[]
        for protocol in ('A','B'):
            for method in BASES+(['stack'] if protocol=='B' else []):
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
            protocol,method,_=p.name.split('-')
            s=pd.read_csv(p).groupby('file').mse.mean().mean()
            frames.append((protocol,method,s))
        d=pd.DataFrame(frames,columns=['protocol','method','mse']).sort_values(['protocol','mse'])
        d.to_csv(RESULT/'source-baselines.csv',index=False)
        save(RESULT/'reference.json',d.groupby('protocol').first().method.to_dict())
if __name__=='__main__':
    run(sys.argv[1:] or ['selection'])
