import pandas as pd
import torch
from common import load,ROLES
from fit_state import device
from context_net import ROOT,saved

@torch.inference_mode()
def main():
    device()
    rows=[]
    for role in ROLES:
        raw=load(role)
        for arm in ('L','Lwide','G'):
            net=saved('mean',arm,42)
            for j in range(0,len(raw['rows']),12):
                ix=slice(j,j+12)
                e=raw['e'][ix].cuda()
                d=net(raw['z'][ix].cuda())
                err=e-d
                mets=[e.square().mean((1,2,3,4)),err.square().mean((1,2,3,4)),
                    e.mean(2).square().mean((1,2,3)),err.mean(2).square().mean((1,2,3)),
                    e[:,:,1:].square().mean((1,2,3,4)),err[:,:,1:].square().mean((1,2,3,4))]
                for r,vals in zip(raw['rows'][ix],torch.stack(mets,1).cpu().numpy()):
                    rows.append(dict(split=role,arm=arm,**r,**dict(zip(['base','mse','base_mean','mean','base_after1','after1'],vals))))
    f=pd.DataFrame(rows)
    f.to_csv(ROOT/'screen_windows.csv.gz',index=False)
    t=f.groupby(['split','arm','file'])[['base','mse','base_mean','mean','base_after1','after1']].mean().groupby(['split','arm']).mean()
    t.to_csv(ROOT/'screen_means.csv')
    print((100*(1-t.mse/t.base)).round(3).unstack(),flush=True)
if __name__=='__main__':
    main()
