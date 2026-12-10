"""Backtest rigid advection inside the observed prefix, before the forecasting origin."""
import pandas as pd
import torch
from driven import SPEEDS,coherence,move
from fit_state import device
from records import records
from signed_model import ROOT
from source_model import inputs

@torch.inference_mode()
def main():
    device()
    rows=[]
    for role in ('fit','source_selection','development','historical','cal5025','cal19050'):
        data=records(role)
        for i in range(0,len(data['rows']),12):
            ix=slice(i,i+12)
            h=inputs(data['pixel_features'][ix].cuda())[:,:,:20]
            train=h[:,:,:8]
            center=train.mean(2,keepdim=True)
            h=h-center
            speed=h.new_tensor(SPEEDS)[coherence(h[:,:,:8]).argmax(1)]
            for age in (1,4,8,12):
                # Compare identical interior cells on both arms, excluding samples from padding.
                true=h[:,:,7+age]
                last=h[:,:,7:8]
                pred=move(last,speed[:,None]*age)[:,:,0]
                xpos=torch.arange(64,device='cuda')[None,:]-speed[:,None]*age
                mask=((xpos>=0)&(xpos<=63))[:,None,None,:]
                def mse(a):
                    return ((true-a).square()*mask).sum((1,2,3))/(mask.sum((1,2,3))*64)
                a,b=mse(last[:,:,0]),mse(pred)
                for row,v,u,s in zip(data['rows'][ix],a.tolist(),b.tolist(),speed.tolist()):
                    rows.append(dict(split=role,**row,lag=age,speed8=s,persistence=v,transport=u))
    pd.DataFrame(rows).to_csv(ROOT/'prefix_backtest.csv.gz',index=False)
if __name__=='__main__':
    main()
