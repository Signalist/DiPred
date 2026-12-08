"""Local oracle attribution on temporal anomalies. Local fit and half-window transfer stay offline."""
import pandas as pd
import torch
from .data import Bases,OUT,ROLES,read_cases,common_tape,common_windows


def center(s):
    return s-s.mean(2,keepdim=True)


def derivative(x,dim):
    n=x.shape[dim]
    i=torch.arange(n,device=x.device)
    return .5*(x.index_select(dim,(i+1).clamp(max=n-1))-x.index_select(dim,(i-1).clamp(min=0)))


def tiles(v):
    n,c,t,h,w=v.shape
    return v.reshape(n,c,t,h//8,8,w//8,8).permute(0,1,3,5,2,4,6).reshape(n,c*(h//8)*(w//8),t,64)


def main():
    base=Bases()
    for role in ROLES:
        uv,rows=read_cases(role)
        for proto in ('A','B'):
            results=[]
            tape=common_tape(base,role,proto,uv,rows)
            for i,j,h,r,b,p,y in common_windows(uv,tape,proto):
                s=center(b.double())
                e=tiles(center((y-b).double()))
                cols=[tiles(v) for v in (s,derivative(s,2),derivative(s,3),derivative(s,4))]
                for name,features in [('amplitude',cols[:1]),('time',cols[1:2]),('position',cols[2:]),('joint',cols)]:
                    z=torch.stack(features,-1)
                    for split,train,test in [('all',slice(None),slice(None)),('early_late',slice(0,10),slice(10,20)),
                                             ('late_early',slice(10,20),slice(0,10))]:
                        a=z[:,:,train].flatten(2,3)
                        v=e[:,:,train].flatten(2,3)[...,None]
                        gram=a.mT@a
                        w=torch.linalg.solve(gram+.001*gram.diagonal(dim1=-2,dim2=-1).clamp_min(1e-14).diag_embed(),a.mT@v)
                        pred=(z[:,:,test].flatten(2,3)@w)[...,0]
                        target=e[:,:,test].flatten(2,3)
                        err=(pred-target).square().mean((1,2))
                        raw=target.square().mean((1,2))
                        for n,(m,ref) in enumerate(zip(err.tolist(),raw.tolist())):
                            row=rows[i+n]
                            results.append(dict(file=row['file'],start=row['start'],re=row['re'],block=j+1,
                                                model=name,split=split,mse=m,baseline=ref))
            pd.DataFrame(results).to_csv(OUT/f'phase-{role}-{proto}.csv.gz',index=False)
            print('phase',role,proto,flush=True)

if __name__=='__main__':
    main()
