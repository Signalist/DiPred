"""Batch-one live issue/reveal latency including the real reference computation, without field tapes."""
import time
import pandas as pd
import torch
from .register import RESULT
from .measure import dataset
from .base import Bases
from .deploy import open_stream

def clock():
    torch.cuda.synchronize()
    return time.monotonic()

@torch.no_grad()
def main():
    data,_=dataset('selection')
    uv=data[:1].cuda()
    b=Bases();out=[]
    for proto in ('A','B'):
        for arm in ('reference','ordered'):
            for repeat in (0,1):
                s=open_stream(uv[:,:,:20],proto,arm,provider=b)
                for j in range(9):
                    t=clock();s.issue();p=clock()
                    if proto=='B':s.reveal(uv[:,:,20*(j+1):20*(j+2)])
                    done=clock()
                    out.append(dict(protocol=proto,arm=arm,repeat=repeat,block=j+1,issue_ms=1000*(p-t),reveal_ms=1000*(done-p)))
    pd.DataFrame(out).to_csv(RESULT/'live-latency.csv',index=False)
if __name__=='__main__':main()
