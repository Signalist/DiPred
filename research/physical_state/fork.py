"""Replay the actual frozen backbone on alternate publications from an identical root."""
import argparse
import copy
import hashlib
import pandas as pd
import torch
from .data import Bases,OUT,ROLES,read_cases
from .model import correct
from .stream import Forecast


@torch.no_grad()
def run(base,role,proto):
    uv,rows=read_cases(role)
    records=[]
    for i in range(0,len(uv),5):
        batch=uv[i:i+5].cuda()
        root=Forecast(batch[:,:,:20],proto,'reference',base)
        for j in range(4):
            root.issue()
            if proto=='B':
                root.reveal(batch[:,:,20*j+20:20*j+40])
        h,r=root.h,root.r
        p0=root.issue()
        digest=hashlib.sha256(torch.cat([h,r,root.native,p0],1).cpu().numpy().tobytes()).hexdigest()
        q=correct('physical',h,r,root.native,p0,root.ops,root.heads['strong','physical'])
        for fraction in (0.,.5,1.):
            stream=copy.copy(root)
            if root.stack is not None:
                # Expert parameters are frozen. Each sibling owns its own online history.
                memo={id(base):base,id(root.stack.head):root.stack.head}
                for expert in root.stack.streams:
                    memo[id(expert.m)]=expert.m
                stream.stack=copy.deepcopy(root.stack,memo)
            p=p0+fraction*(q-p0)
            if proto=='A':
                stream.h=p.detach().clone()
                stream.r=stream.h-stream.native
            for j in range(4,8):
                if j>4:
                    p=stream.issue()
                y=batch[:,:,20*j+20:20*j+40]
                for arm,output in [('issued',p),('native',stream.native)]:
                    err=(output-y).double()
                    mse=err.square().mean((1,2,3,4))
                    dyn=(err-err.mean(2,keepdim=True)).square().mean((1,2,3,4))
                    for n in range(len(p)):
                        row=rows[i+n]
                        records.append(dict(file=row['file'],start=row['start'],re=row['re'],block=j+1,
                                            arm=arm,fraction=fraction,mse=float(mse[n]),dynamic=float(dyn[n]),
                                            root=digest))
                if proto=='B':
                    stream.reveal(y)
    pd.DataFrame(records).to_csv(OUT/f'fork-{role}-{proto}.csv.gz',index=False)
    print('fork',role,proto,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('roles',nargs='*')
    args=ap.parse_args()
    base=Bases()
    for role in args.roles or ROLES:
        for proto in ('A','B'):
            run(base,role,proto)
