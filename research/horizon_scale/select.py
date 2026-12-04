"""Validate capacity on full epochs before assessing any held fitness."""
import sys
import pandas as pd
import numpy as np
from .train import fit
from .data import OUT,CFG,get,read_json,save_json,setup,digest


def run():
    base=read_json(OUT/'architecture.json')
    rows=[];chosen={}
    screen=pd.read_csv(OUT/'screen.csv').groupby(['w','lr']).ratio.mean()
    for l in CFG['lengths']:
        tr=get('fit',l);va=get('selection',l)
        candidates=[]
        for w in CFG['widths']:
            path=OUT/'A'/str(l)/'direct' if w==base['w'] else OUT/'A-width'/str(l)/str(w)
            lr=float(screen.loc[w].idxmin())
            if w==base['w']:lr=base['lr']
            def one(seed):
                loc=path/str(seed)
                if (loc/'fit.json').exists():return read_json(loc/'fit.json')
                return fit('direct',w,lr,seed,l,tr,va,loc)
            rec=one(42)
            info=dict(L=l,w=w,lr=lr,mse=rec['mse'],directory=str(path.relative_to(OUT)))
            candidates.append(info);rows.append(info)
        best=min(candidates,key=lambda x:x['mse'])
        path=OUT/best['directory']
        scores=[]
        for seed in CFG['seeds']:
            loc=path/str(seed)
            r=read_json(loc/'fit.json') if (loc/'fit.json').exists() else fit('direct',best['w'],best['lr'],seed,l,tr,va,loc)
            scores.append(1-r['mse']/r['native'])
        chosen[str(l)]=dict(**best,gain=np.mean(scores))
    mid=max([40,100],key=lambda l:chosen[str(l)]['gain'])
    pd.DataFrame(rows).to_csv(OUT/'capacity.csv',index=False)
    save_json(OUT/'selection.json',dict(lengths=chosen,C=[20,mid,200],
        weights={str(p.relative_to(OUT)):digest(p) for d in ('A','A-width') for p in (OUT/d).rglob('*.pt')}))


if __name__=='__main__':setup();run()
