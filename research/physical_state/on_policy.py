"""Source-only A follow-up: refit the same basis on its own published histories, retaining incumbent support."""
import json
import pandas as pd
import torch
from .data import Bases,OUT,read_cases,common_tape,common_windows
from .fit import load_weights
from .model import Moments,design
from .stream import Forecast
from .score import Scores


def add(stats,z,e,i,j):
    z=z[:,:,:,j%2::2,(i+j)%2::2]
    e=e[:,:,:,j%2::2,(i+j)%2::2]
    for c in range(2):
        for g in range(4):
            sl=slice(5*g,5*g+5)
            stats[c][g].add(z[:,c,sl].reshape(-1,8),e[:,c,sl].reshape(-1,1))


@torch.no_grad()
def main():
    base=Bases()
    ops,heads=load_weights('A')
    train,rows=read_cases('fit')
    pair=common_tape(base,'fit','A',train,rows)
    val,meta=read_cases('selection')
    scores=Scores(meta)
    models={}
    for arm in ('physical','conditioned','direct'):
        stats=[[Moments() for _ in range(4)] for _ in range(2)]
        for i,j,h,r,b,p,y in common_windows(train,pair,'A'):
            add(stats,design(arm,h,r,b,p,ops),y-p,i,j)
        for i in range(0,len(train),4):
            seq=train[i:i+4].cuda()
            stream=Forecast(seq[:,:,:20],'A',arm,base,(ops,heads))
            for j in range(9):
                h,r=stream.h,stream.r
                stream.issue()
                b,p=stream.native,stream.reference
                y=seq[:,:,20*j+20:20*j+40]
                add(stats,design(arm,h,r,b,p,ops),y-p,i,j)
        new=torch.stack([torch.stack([s.solve()[:,0] for s in row]) for row in stats])
        models[arm]=new.tolist()
        new_heads={**heads,('strong',arm):new}
        for i in range(0,len(val),5):
            seq=val[i:i+5].cuda()
            stream=Forecast(seq[:,:,:20],'A',arm,base,(ops,new_heads))
            for j in range(9):
                p=stream.issue()
                scores.add(i,j,arm,p,seq[:,:,20*j+20:20*j+40],seq[:,:,:20])
        print('on policy',arm,flush=True)
    scores.save('on-policy-selection-A')
    (OUT/'on-policy-weights.json').write_text(json.dumps(models)+'\n')

if __name__=='__main__':
    main()
