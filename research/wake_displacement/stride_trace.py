"""First source file, origin zero: track learned first-frame feedback until failure."""
import torch
import pandas as pd
from forecast import Forecast
from signals import design,summarize
from state_data import acquire,UNIT,unpack
from geometry import ROOT,correction
from rollout200 import inputs

@torch.no_grad()
def main():
    rows,arr=inputs('source_selection')
    records=[]
    for arm in ('gain','shift','direct'):
        engine=Forecast(arm,42)
        h=arr[:1,:,:20].cuda().contiguous()
        for j in range(200):
            b,raw,_,_=acquire(engine.native,h)
            f=(raw-engine.stats['mean'])/engine.stats['scale']
            v=b+UNIT*unpack(engine.direct(f)[0])
            w=b-h.mean(2,keepdim=True)
            if arm=='direct':
                q=torch.zeros((1,20,2,2,2),device=h.device)
                d=torch.zeros_like(b)
            else:
                x=(design(summarize(f),'full')-engine.scales['mu'])/engine.scales['scale']
                q=engine.model(x)
                d=correction(w,q,arm)
            pred=v[:,:,:1]+d[:,:,:1]
            mse=(pred.double()-arr[:1,:,20+j:21+j].cuda()).square().mean()
            records.append(dict(file=rows[0]['file'],origin=0,arm=arm,seed=42,lead=j+1,
                hist_peak=h.abs().max().item(),pred_peak=pred.abs().max().item(),real_peak=arr[0,:,20+j].abs().max().item(),
                direct_peak=v[:,:,0].abs().max().item(),feature_peak=f.abs().max().item(),
                qx=q[:,0,...,0].mean().item(),qy=q[:,0,...,1].mean().item(),
                max_abs_q=q[:,0].abs().max().item(),correction_peak=d[:,:,0].abs().max().item(),mse=mse.item()))
            if not torch.isfinite(pred).all():break
            h=torch.cat((h[:,:,1:],pred),2).contiguous()
    pd.DataFrame(records).to_csv(ROOT/'stride/first_case_trace.csv',index=False)
if __name__=='__main__':main()
