"""Offline source-validation gradients in the same 64-dimensional physical readout parameter space."""
import pandas as pd
import torch
from .data import Bases,OUT,common_tape,common_windows,read_cases
from .fit import load_weights
from .model import design,evolve,shifted


def main():
    base=Bases()
    uv,rows=read_cases('selection')
    for proto in ('A','B'):
        ops,heads=load_weights(proto)
        tape=common_tape(base,'selection',proto,uv,rows)
        records=[]
        for i,j,h,r,b,p,y in common_windows(uv,tape,proto):
            z=design('physical',h,r,b,p,ops).unflatten(2,(4,5))
            w=heads['strong','physical'].expand(len(h),-1,-1,-1).clone().requires_grad_(True)
            def project(weights):
                return (z*weights[:,:,:,None,None,None,:]).sum(-1).flatten(2,3)
            forecast=p+project(w)
            target=(forecast-y).square().flatten(1).mean(1)
            gy,=torch.autograd.grad(target.sum(),w,retain_graph=True)
            vectors={}
            for space,offset,boundary in [('physical',0,h),('residual',b,r)]:
                s=forecast-offset
                defect=s-evolve(shifted(s,boundary),ops[space])
                gg,=torch.autograd.grad(defect.square().flatten(1).mean(1).sum(),w,retain_graph=True)
                vectors[space]=gg
            for space,g in vectors.items():
                dot=(g*gy).flatten(1).sum(1)
                cos=dot/(g.flatten(1).norm(dim=1)*gy.flatten(1).norm(dim=1)).clamp_min(1e-24)
                alignment=(vectors['physical']*vectors['residual']).flatten(1).sum(1)
                alignment/= (vectors['physical'].flatten(1).norm(dim=1)*vectors['residual'].flatten(1).norm(dim=1)).clamp_min(1e-24)
                rms=project(g).square().flatten(1).mean(1).sqrt().clamp_min(1e-20)
                normal=g/rms[:,None,None,None]
                for k in (1e-5,.0001,.001,.005):
                    updated=p+project(w.detach()-k*normal)
                    change=(updated-y).double().square().flatten(1).mean(1)-(forecast-y).double().square().flatten(1).mean(1)
                    for n,row in enumerate(rows[i:i+len(h)]):
                        records.append(dict(file=row['file'],start=row['start'],block=j+1,constraint=space,step=k,
                                            dot=float(dot[n]),cosine=float(cos[n]),between=float(alignment[n]),mse_change=float(change[n])))
        pd.DataFrame(records).to_csv(OUT/f'parameter-grad-{proto}.csv.gz',index=False)
        print('parameter gradients',proto,flush=True)

if __name__=='__main__':
    main()
