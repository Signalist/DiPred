"""Challenge the original source-selected anchors with every released long-head seed, under both clocks."""
import sys
import torch
import pandas as pd
from .register import HERE,RESULT,read,save
from .base import Bases
from .measure import dataset,replay,save_tables

def variants():
    # Replayed original seed 42 for the first five families is already in the primary baseline runner.
    usual=('simple','mean318','archived_direct','free_fresh','split')
    extra=('strong_free','strong_split','corr_refit')
    return [k+'_s'+str(s) for k in usual+extra for s in (42,7,109) if k in extra or s!=42]

def main(roles):
    if any(role!="selection" for role in roles) and not (HERE/"candidate-lock.json").exists():
        raise RuntimeError("Confirmation requires the candidate lock")
    base=Bases()
    for role in roles:
        uv,rows=dataset(role); folder=RESULT/role
        for proto in ('A','B'):
            for k in variants():
                families=[k]
                if proto=='B' and not k.startswith('simple'):families.append(k+'_reset')
                for name in families:
                    tag=proto+'-'+name
                    path=folder/(tag+'-cost.json')
                    if path.exists():continue
                    with torch.no_grad():bucket,t=replay(base,name,proto,uv,rows)
                    save_tables(bucket,folder,tag)
                    save(path,dict(seconds=t,forecasts=9*len(rows),seed=int(k.split('_s')[-1])))
        print('archive',role,flush=True)
    if 'selection' in roles:
        out=[]
        for p in (RESULT/'selection').glob('*-blocks.csv.gz'):
            terms=p.name.split('-')
            if len(terms)!=3:continue
            proto,k=terms[:2]
            d=pd.read_csv(p)
            out.append(dict(protocol=proto,method=k,mse=d.groupby('file').mse.mean().mean()))
        d=pd.DataFrame(out).sort_values(['protocol','mse'])
        d.to_csv(RESULT/'expanded-source-baselines.csv',index=False)
        refs=d.groupby('protocol').first().method.to_dict()
        refs['Bstatic']=d[(d.protocol=='B')&(~d.method.isin(['P0','P1','P2','stack']))].iloc[0].method
        save(RESULT/'denominators.json',refs)
        save(RESULT/'reference.json',refs)
        print('denominators',refs)
if __name__=='__main__':main(sys.argv[1:] or ['selection'])
