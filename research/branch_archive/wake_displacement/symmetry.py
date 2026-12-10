"""Separate the directional and sign-invariant parts of a learned translation."""
import argparse
import torch
import pandas as pd
from geometry import ROOT,ROLES,baselines,panel,correction
from signals import summarize,design,Head

@torch.no_grad()
def run(seeds):
    models=baselines()
    stats=torch.load(ROOT/'method/stats.pt')
    rows=[]
    for role in ROLES[1:]:
        p=panel(role,models)
        x=(design(summarize(p['f']),'full')-stats['mu'])/stats['scale']
        for seed in seeds:
            model=Head(x.shape[-1]).cuda()
            model.load_state_dict(torch.load(ROOT/'method'/f'shift_{seed}.pt')['model'])
            q=model(x)
            plus=correction(p['field'],q,'shift')
            minus=correction(p['field'],-q,'shift')
            odd=(plus-minus)/2
            even=(plus+minus)/2
            r=p['y']-p['direct']
            # Exact additive attribution for the squared field error.
            values=dict(error=r.square(),net=plus*(2*r-plus),direction_credit=odd*(2*r-plus),
                even_credit=even*(2*r-plus),odd_only=odd*(2*r-odd),even_only=even*(2*r-even))
            mat=torch.stack([a.mean((1,3,4)) for a in values.values()],-1).cpu().numpy()
            for row,v in zip(p['rows'],mat):
                rows.extend((role,row['file'],row['origin'],row['re'],seed,t+1,*u) for t,u in enumerate(v))
    out=pd.DataFrame(rows,columns=['split','file','origin','re','seed','lead',*values])
    out.to_csv(ROOT/'symmetry.csv.gz',index=False)
    table=out.groupby(['split','file'])[['error','net','direction_credit','even_credit']].mean().groupby('split').mean()
    print((100*table.iloc[:,1:].div(table.error,axis=0)).round(3))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',type=int,nargs='+',default=[42,7,109])
    run(p.parse_args().seeds)
