"""Optimization check on measured fit windows, independently of model selection."""
import numpy as np
import pandas as pd
import torch
from records import records
from signed_model import ROOT,features,load_net,Estimator
from state_data import UNIT
from fit_state import device

def main():
    device()
    tr,va=records('fit'),records('source_selection')
    ids=[]
    for file in sorted(set(r['file'] for r in tr['rows'])):
        rows=[i for i,r in enumerate(tr['rows']) if r['file']==file]
        ids.extend(rows[k] for k in np.linspace(0,len(rows)-1,4,dtype=int))
    def xy(data,ix):
        px,b,v,y=[data[k][ix].cuda() for k in ('pixel_features','native','direct','truth')]
        return features(px,b,v,'moving_phase'),y-v
    points=[]
    full,scale=load_net('moving_phase',42)
    for role,data,indices in [('sampled_fit',tr,ids),('source_selection',va,list(range(len(va['rows']))))]:
        with torch.no_grad():
            for j in range(0,len(indices),8):
                ix=indices[j:j+8]
                x,e=xy(data,ix)
                d=full(x/scale)
                val=torch.stack((e.square().mean((1,2,3,4)),(e-d).square().mean((1,2,3,4))),1).cpu().numpy()
                points.extend(dict(role=role,**data['rows'][k],direct=a,estimated=b) for k,(a,b) in zip(ix,val))
    pd.DataFrame(points).to_csv(ROOT/'fit_transfer.csv',index=False)
    x,e=xy(tr,[ids[0],ids[-1]])
    torch.manual_seed(42)
    net=Estimator('moving_phase').cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.001)
    logs=[]
    for step in range(501):
        d=net(x/scale)
        loss=((d-e)/UNIT).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        logs.append(dict(step=step,mse=loss.item()*UNIT**2,grad=net.shared.weight.grad.norm().item(),power=d.square().mean().item()))
        if step<500:
            opt.step()
    pd.DataFrame(logs).to_csv(ROOT/'tiny_fit.csv',index=False)
    print(logs[0],logs[-1],flush=True)
if __name__=='__main__':
    main()
