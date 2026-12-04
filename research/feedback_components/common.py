from pathlib import Path
import numpy as np
import pandas as pd
import torch
from research.memory_age import common as age
from research.memory_age.panels import stream
from research.window_transfer import common as w
from research.window_transfer.train import restored
from research.window_transfer.model import predict_increment

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
CACHE=w.CACHE.parent/'feedback-components'
ROLES=('assessment','external','long','expanded')
SEEDS=w.SEEDS
BANDS={'all':(0,200),'1-20':(0,20),'21-40':(20,40),'41-100':(40,100),'101-200':(100,200)}
mean=lambda a:a.mean((1,3),keepdim=True)


def family(arm,which,seed):
    return age.restore(arm,seed) if which=='mixed' else restored(arm,seed)


def chosen(arm,seed):
    return family(arm,w.read_json(OUT/'reference.json')['choice'][arm],seed)


def cohort(role,group):
    return role+'_'+group if role in ('long','expanded') else role


@torch.no_grad()
def select():
    (h,b,y),ids,p,t=stream('selection')
    args=w.inputs(h,b,y,p,t);scores={};choices={}
    for a in ('map','GF'):
        scores[a]={}
        for f in ('mixed','latest'):
            result=[]
            for seed in SEEDS:
                net=family(a,f,seed);base=b+w.frozen(h,b,seed)
                pred=torch.cat([predict_increment(net,*(x[i:i+1] for x in args)) for i in range(len(h))])
                mse=(y-(base+pred)).double().square().mean((1,2,3,4,5)).cpu().numpy()
                result.append(float(pd.Series(mse).groupby([r[0] for r in ids]).mean().mean()))
            scores[a][f]=result
        choices[a]=min(scores[a],key=lambda k:np.mean(scores[a][k]))
    w.save_json(OUT/'reference.json',dict(scores=scores,choice=choices,protocol=w.digest(HERE/'protocol.json')))
    print(choices,scores,flush=True)


if __name__=='__main__':w.setup();select()
