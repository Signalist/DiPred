"""Switch exactly one publication. Both branches use a common tail, as in long_residual_innovation/pulse.py."""
import copy
import sys
import pandas as pd
import torch
from .register import HERE,RESULT,read
from .base import Bases
from .measure import dataset
from .stream import Stream
from .train import load_head
from .tape import tape,Refreshed

@torch.no_grad()
def run(role):
    base=Bases()
    data,rows=dataset(role)
    refs=read(RESULT/'reference.json')
    results=[]
    for proto,method in refs.items():
        net=load_head(proto,'ordered',42)
        fields=None if proto=='A' else tape(base,role,proto,method,data,rows)
        for i in range(0,len(data),5):
            uv=data[i:i+5].cuda()
            src=base if proto=='A' else Refreshed(uv,fields[i:i+len(uv)].cuda())
            stream=Stream(src,method,proto[0],uv[:,:,:20],net)
            for j in range(9):
                p=stream.issue()
                y=uv[:,:,20*(j+1):20*(j+2)]
                if j in (1,4,7):
                    baseline=stream.last_base
                    variants=[baseline,baseline+.5*(p-baseline),p]
                    siblings=[copy.copy(stream) for _ in variants]
                    for s,v in zip(siblings,variants):
                        s.issued=v
                        if proto!='A':
                            s.pending=v
                            s.reveal(y)
                    outcomes=variants
                    for k in range(j,9):
                        target=uv[:,:,20*(k+1):20*(k+2)].double()
                        if k>j:
                            if proto=='A':
                                # Exact same existing frozen SimpleRes tail used in the earlier pulse tool.
                                outcomes=list(base.e.local(torch.cat(outcomes).contiguous())[1].split(len(uv)))
                            else:
                                outcomes=[s.issue() for s in siblings]
                                for s in siblings:s.reveal(target.float())
                        e=target[None]-torch.stack(outcomes).double()
                        avg=e.mean(3,keepdim=True)
                        mse=e.square().mean((2,3,4,5)).cpu().numpy()
                        dyn=(e-avg).square().mean((2,3,4,5)).cpu().numpy()
                        for a,alpha in enumerate((0.,.5,1.)):
                            for n,r in enumerate(rows[i:i+len(uv)]):
                                results.append(dict(protocol=proto,seed=42,file=r['file'],start=r['start'],
                                    group=r['group'],root=j+1,offset=k-j,alpha=alpha,mse=mse[a,n],dynamic=dyn[a,n],
                                    gain=mse[0,n]-mse[a,n],tail='simple' if proto=='A' else 'common ordered with real reveal'))
                if proto!='A':stream.reveal(y)
    pd.DataFrame(results).to_csv(RESULT/(role+'-fork.csv.gz'),index=False,float_format='%.12g')
if __name__=='__main__':
    for role in sys.argv[1:]:run(role)
