"""Matched origin-zero trajectory study with explicit 40 vs 800 denoises."""
import time
import pandas as pd
import torch
from evaluate import metrics
from forecast import Forecast
from geometry import ROOT,ROLES
from rollout200 import inputs

@torch.inference_mode()
def main():
    directory=ROOT/'stride'
    directory.mkdir(exist_ok=True)
    rows,receipts,leads,failures=[],[],[],[]
    for role in ROLES[1:]:
        meta,data=inputs(role)
        ids=[i for i,record in enumerate(meta) if record['origin']==0]
        observed=data[ids,:,:20].cuda().contiguous()
        truth=data[ids,:,20:].cuda()
        for arm in ('native','simple','direct','shift','gain'):
            engine=Forecast(arm,42)
            first={}
            for stride in (20,1):
                history=observed
                active=torch.arange(len(ids),device="cuda")
                released=torch.full_like(truth,float("nan"))
                common=torch.full_like(truth,float("nan"))
                count=0
                torch.cuda.synchronize()
                start=time.monotonic()
                for step in range(200//stride):
                    pred,d,native,calls=engine.components(history)
                    if step==0:
                        if stride==20:first[arm]=pred[:,:,:1].clone()
                        else:torch.testing.assert_close(first[arm],pred[:,:,:1],rtol=0.,atol=0.)
                    count+=calls
                    accepted=pred[:,:,:stride].contiguous()
                    startlead=step*stride
                    finite=accepted.isfinite().flatten(1).all(1)
                    for j in torch.where(~finite)[0].cpu().tolist():
                        failures.append(dict(split=role,arm=arm,stride=stride,file=meta[ids[active[j].item()]]['file'],
                            first_invalid_lead=startlead+1,history_peak=history[j].abs().max().item(),
                            native_finite=bool(native[j].isfinite().all()),direct_finite=bool(d[j].isfinite().all())))
                    released[active,:,startlead:startlead+stride]=torch.where(finite[:,None,None,None,None],accepted,torch.nan)
                    common[active,:,startlead:startlead+stride]=d[:,:,:stride]
                    history=accepted if stride==20 else torch.cat((history[:,:,1:],accepted),2).contiguous()
                    if not finite.all():
                        active=active[finite]
                        history=history[finite]
                        if not len(active):break
                torch.cuda.synchronize()
                elapsed=time.monotonic()-start
                pred=released.double()
                v=common.double()
                assert pred.shape==truth.shape and count<=len(ids)*4*(200//stride)
                receipts.append(dict(split=role,arm=arm,stride=stride,files=len(ids),total_denoises=count,
                                     scheduled_denoises_per_case=4*(200//stride),completed=len(active),batch_seconds=elapsed))
                m,l=metrics(pred,truth.double(),v)
                m.update(later_mse=l[:,20:].mean(1),last_window_mse=l[:,-20:].mean(1))
                values=torch.stack(list(m.values()),1).cpu().numpy()
                fs=l.cpu().numpy()
                for j,idx in enumerate(ids):
                    key=dict(split=role,arm=arm,stride=stride,file=meta[idx]['file'],re=meta[idx]['re'],origin=0,seed=42)
                    rows.append(dict(**key,**dict(zip(m,values[j]))))
                    leads.extend(dict(**key,lead=t+1,mse=score) for t,score in enumerate(fs[j]))
                print(role,arm,stride,count,round(elapsed,2),float(l.mean()),flush=True)
                pd.DataFrame(failures,columns=['split','arm','stride','file','first_invalid_lead','history_peak','native_finite','direct_finite']).to_csv(directory/'failures.csv',index=False)
                pd.DataFrame(rows).to_csv(directory/'origins.csv',index=False)
                pd.DataFrame(leads).to_csv(directory/'leads.csv.gz',index=False)
                pd.DataFrame(receipts).to_csv(directory/'cost.csv',index=False)

if __name__=='__main__':main()
