"""Freeze the common head, then measure alignment of the additional history alone."""
import numpy as np
import pandas as pd
import torch
from experiment import ROOT,ROLES,init,folds
from readouts import models,batches,moments,solve,PENALTIES
from fit_state import load_split
from state_data import UNIT

@torch.no_grad()
def main():
    corpus={r:load_split(r) for r in ROLES}
    base,common=init()
    records,choices=[],[]
    for fold,files in enumerate(folds(corpus['fit']['rows'])):
        for seed in (42,7):
            nets=models(fold,seed)
            env=(base,common,torch.load(ROOT/f'fold{fold}/stats.pt'),{a:nets[a] for a in ('k1','fir')})
            G,C,yy=moments(batches(corpus,'fit',files,env))
            V,U,vy=moments(batches(corpus,'source_selection',None,env))
            saved=torch.load(ROOT/'scores'/f'cross_{fold}_{seed}'/'heads.pt',map_location='cuda')
            width=saved['A'].shape[0]-16
            a=saved['A'][:width].double()
            heads={}
            for k in ('fir_prev','k1_prev','k1_same','k1_delta'):
                # Remove train-fitted linear prediction of side input by common features.
                transform=solve(G[k][:width,:width],G[k][:width,width:],.001)
                mapping=torch.cat((-transform,torch.eye(16,device='cuda',dtype=a.dtype)))
                residual_cross=mapping.T@(C[k]-G[k][:,:width]@a)
                gram=mapping.T@G[k]@mapping
                options=[]
                for r in (*PENALTIES,100.,float('inf')):
                    # No intercept among the residualized history channels.
                    scale=gram.diag().clamp_min(1.e-10).sqrt()
                    normalized=gram/(scale[:,None]*scale[None])
                    h=torch.zeros_like(residual_cross) if np.isinf(r) else torch.linalg.solve(
                        normalized+r*torch.eye(16,device=gram.device,dtype=gram.dtype),
                        residual_cross/scale[:,None])/scale[:,None]
                    weight=torch.cat((a,torch.zeros_like(h)))+mapping@h
                    loss=vy+((weight*(V[k]@weight-2*U[k])).sum()/32).item()
                    options.append((loss,r,weight.float()))
                loss,r,heads[k]=min(options,key=lambda e:e[0])
                choices.append(dict(fold=fold,seed=seed,arm=k,penalty=r,validation=loss*UNIT**2))
            for role in ROLES[1:]:
                for rows,_,v,y,e,d in batches(corpus,role,None,env):
                    A=d['A']@saved['A']
                    for k,w in heads.items():
                        delta=d[k]@w-A
                        alignment=(2*(e-A)*delta).mean((2,3,4))*UNIT**2
                        power=delta.square().mean((2,3,4))*UNIT**2
                        mse=(e-A-delta).square().mean((2,3,4))*UNIT**2
                        mat=torch.stack((alignment,power,mse),-1).cpu().numpy()
                        for row,leads in zip(rows,mat):
                            records.extend(dict(**row,fold=fold,seed=seed,arm=k,split=role,lead=j+2,
                                alignment=f[0],energy=f[1],mse=f[2]) for j,f in enumerate(leads))
    pd.DataFrame(records).to_csv(ROOT/'conditional.csv.gz',index=False)
    pd.DataFrame(choices).to_csv(ROOT/'conditional_selection.csv',index=False)
if __name__=='__main__':
    main()
