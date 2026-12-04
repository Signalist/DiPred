"""Choose bounded online updates on source streams then reset at every evaluation trajectory."""
import pandas as pd
from .data import CFG,OUT,digest,json,write_json
from .evaluate import run

OPTIONS=[(.0001,1,1),(.0003,1,1),(.0001,2,4)]

def main():
    if not (OUT/'stage-I.json').is_file():raise RuntimeError('Complete and score stage I first')
    candidates={f'{k}_{i}':(k,opt) for k in ('direct','ts') for i,opt in enumerate(OPTIONS)}
    for seed in CFG['seeds']:run('selection','tune',seed,candidates)
    g=pd.concat([pd.read_csv(OUT/'frames'/f'tune-selection-{s}.csv.gz').assign(seed=s) for s in CFG['seeds']])
    s=g[g.window>=2].groupby(['file','seed','model']).mse.mean().groupby('model').mean()
    fail=g.groupby('model').failed.max()
    rank={}
    for k in ('direct','ts'):
        choices=[n for n in candidates if n.startswith(k+'_') and not fail[n]]
        positive=min(choices,key=s.get)
        best=min([k]+choices,key=s.get)
        rank[k]=dict(positive=candidates[positive][1],selected=[0,0,1] if best==k else candidates[best][1],
                     mse={n:float(s[n]) for n in [k]+choices})
    write_json(OUT/'online-lock.json',dict(options=rank,fixed_sha=digest(OUT/'fixed-lock.json'),
               stage_I_sha=digest(OUT/'stage-I.json'),trainable='net.future.weight and bias'))
    options={k+'_online':(k,rank[k]['positive']) for k in rank}
    for role in ('locked12','historical22','short'):
        for seed in CFG['seeds']:run(role,'online',seed,options)
if __name__=='__main__':main()
