"""Change a frozen model's input and verification clock without acquiring extra flow observations."""
import numpy as np
import pandas as pd
import torch
from complement.data import records,storage
from .engines import ROOT,Suite
from .evaluate import configure,moments

def source_prefix(coarse,stride):
    # Linear interpolation uses only the same 20 measured samples ending at release.
    pos=19+torch.arange(-19,1,device=coarse.device)/stride
    left=pos.floor().long();right=pos.ceil().long()
    w=(pos-left)[None,None,:,None,None]
    return coarse[:,:,left]+w*(coarse[:,:,right]-coarse[:,:,left])

def run(tag):
    configure('cuda');suite=Suite(seed=42);rows=[]
    offsets=np.arange(16,801,16)
    for r in records(tag):
        v=torch.from_numpy(np.array(np.load(storage(r),mmap_mode='r'))).cuda()
        origins=(400,700);y=torch.stack([v[:,o+offsets] for o in origins])
        for stride in (1,4,16):
            x=torch.stack([v[:,o-19*stride:o+1:stride] for o in origins])
            for h,prefix in [('index',x),('source',source_prefix(x,stride))]:
                for f,scale in [('index',stride),('source',1)]:
                    H=20*int(np.ceil(offsets[-1]/scale/20));ids=torch.tensor(offsets//scale-1,device=v.device)
                    for arm in ('mean','reference','full','handoff','small','dmd','harmonic','anchor','linear','local_handoff'):
                        pred,c=suite.run(arm,prefix,H);mat=moments(x,y,pred.index_select(2,ids))
                        for o,z in zip(origins,mat):
                            rows.append(dict(file=r['file'],condition=r['re'],origin=o,stride=stride,history=h,future=f,arm=arm,
                                             mse=z[0],truth=z[1],change=z[2],cross=z[3],calls=c,instants=50,last_s=4))
    df=pd.DataFrame(rows)
    g=df[df.stride==1].groupby(['file','origin','arm']).mse
    assert (g.max()-g.min()).abs().max()<1.e-8
    df.to_csv(ROOT/'results'/f'reclock_{tag}.csv.gz',index=False)
if __name__=='__main__':
    import sys
    run(sys.argv[1])
