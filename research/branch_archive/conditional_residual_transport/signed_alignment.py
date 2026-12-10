"""Post-screen test of global amplitude miscalibration; no architecture selection."""
import pandas as pd
import torch
from fit_state import device,probability
from common import load
from signed_point import ROOT,load_point

@torch.inference_mode()
def main():
    device()
    fit=load('fit')
    weights=torch.tensor(probability(fit['rows']),dtype=torch.float64,device='cuda')
    b=pd.read_csv(ROOT/'signed_bands_42.csv.gz')
    cols=['base','power','dot']
    grouped=b.groupby(['split','arm','file','origin','lead'])[cols].sum()
    files=grouped.groupby(['split','arm','file']).mean()
    rows=[]
    for arm in ('contrast','plain'):
        net=load_point(arm)
        moments=torch.zeros(2,device='cuda',dtype=torch.float64)
        for j in range(0,len(weights),8):
            ix=slice(j,j+8)
            d=net(fit['z'][ix].cuda())
            err=fit['e'][ix].cuda()
            vals=torch.stack([(d*err).double().mean((1,2,3,4)),d.double().square().mean((1,2,3,4))],1)
            moments+=weights[ix]@vals
        alpha=(moments[0]/moments[1]).item()
        for (split,file),r in files.xs(arm,level='arm').iterrows():
            rows.append(dict(split=split,file=file,arm=arm,train_alpha=alpha,
                        baseline_mse=r.base,issued_mse=r.base+r.power-2*r['dot'],
                        calibrated_mse=r.base+alpha**2*r.power-2*alpha*r['dot']))
    pd.DataFrame(rows).to_csv(ROOT/'signed_global_amplitude.csv',index=False)
if __name__=='__main__':main()
