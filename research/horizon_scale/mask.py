"""Ablate previous residual information with an identical fitted direct M1 head."""
import sys
import numpy as np
import pandas as pd
from .data import OUT, CFG, get, read_json, setup
from .online import stream_run
from .analyze import VAL, BANDS, pairs, meanframe


def run(residual_only=False):
    diagnostic="zero-residual" if residual_only else "masked"
    lock=read_json(OUT/'C-lock.json')
    results=[]
    for l in read_json(OUT/'selection.json')['C']:
        data=get('assessment',l,True)
        for a in ((0,) if residual_only else (0,1)):
            tag='direct1A%d'%a
            rows=[]
            for seed in CFG['seeds']:
                stream_run(data,diagnostic,l,'direct1',seed,lock['learning_rates'][str(l)] if a else 0,
                           tag,use_memory=residual_only,zero_residual=residual_only)
                for lab,role in [('observed','assessment'),('withheld',diagnostic)]:
                    folder=OUT/'online'/role/str(l)/tag
                    v=np.load(folder/(str(seed)+'.npz'))['v']
                    info=pd.read_csv(folder/(str(seed)+'.csv.gz'))
                    for band,i,j in [('all',0,l)]+[('%d-%d'%(i,j),i-1,j) for i,j in BANDS if j<=l]:
                        scores=pd.DataFrame(v[:,:,i:j].mean((1,2)),columns=VAL)
                        rows.append(scores.assign(file=info.file,seed=seed,arm=lab,band=band,k=info.k))
            t=pd.concat(rows)
            for panel,x in [('cold',t[t.k==0]),('post',t[t.k>0]),('full',t)]:
                tr=meanframe(x,['file','seed','arm','band'])
                for band,g in tr.groupby('band'):
                    p=pairs(g,['withheld'])[0]
                    if panel=='cold':assert p['gain']==0
                    results.append(dict(L=l,A=a,panel=panel,band=band,**p))
    pd.DataFrame(results).to_csv(OUT/('feedback-zero-residual.csv' if residual_only else 'feedback-withheld.csv'),index=False)


if __name__=='__main__':setup();run('residual' in sys.argv[1:])
