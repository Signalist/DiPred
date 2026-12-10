"""Measure how much of the trained correction is produced by recurrent feedback."""
import pandas as pd
import torch
from records import records
from signed_model import ROOT,features,load_net
from fit_state import device

@torch.inference_mode()
def main():
    device()
    rows=[]
    for role in ('source_selection','development','historical'):
        data=records(role)
        for seed in (42,7,109):
            net,scale=load_net('phase_driven',seed)
            for i in range(0,len(data['rows']),8):
                ix=slice(i,i+8)
                px,b,v,y=[data[k][ix].cuda() for k in ('pixel_features','native','direct','truth')]
                z=features(px,b,v,'phase_driven')/scale
                d=net(z)
                q=net(z,source_only=True)
                t=d-q
                eq=y-v-q
                energy=t.square().mean((1,3,4))
                alignment=(2*eq*t).mean((1,3,4))
                values=torch.stack([energy,alignment,alignment-energy,q.square().mean((1,3,4)),d.square().mean((1,3,4))],-1).cpu().numpy()
                for r,series in zip(data['rows'][ix],values):
                    rows.extend(dict(split=role,seed=seed,**r,lead=t+1,state_energy=a,alignment=b,net=c,
                                     source_energy=d,total_energy=e) for t,(a,b,c,d,e) in enumerate(series))
    pd.DataFrame(rows).to_csv(ROOT/'state_use.csv.gz',index=False)
if __name__=='__main__':
    main()
