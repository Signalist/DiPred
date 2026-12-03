"""Frozen full direct path plus a learned field transform, supervised only on velocities."""
import numpy as np
import pandas as pd
import torch
from fit_state import probability
from evaluate import metrics
from geometry import ROOT,ROLES,UNIT,panel,baselines,correction
from signals import Head,design,summarize

ARMS=('shift','gain','add','shift_misaligned')
SEEDS=(42,7,109)
def increment(field,q,arm):
    if arm=='shift_misaligned':
        field=field.roll(field.shape[-1]//2,-1)
        arm='shift'
    return correction(field,q,arm)

def run():
    common=baselines()
    panels={r:panel(r,common) for r in ROLES}
    for p in panels.values():
        p['x']=design(summarize(p.pop('f')),'full')
    tr=panels['fit']
    va=panels['source_selection']
    sd,mu=torch.std_mean(tr['x'],(0,1,2,3),unbiased=False)
    scale=sd.clamp_min(.01)
    for p in panels.values():
        p['x']=(p['x']-mu)/scale
    folder=ROOT/'method'
    folder.mkdir(exist_ok=True)
    torch.save(dict(mu=mu,scale=scale),folder/'stats.pt')
    windows,frames,logs=[],[],[]
    for seed in SEEDS:
        order=np.random.default_rng(seed).choice(len(tr['rows']),(1200,12),p=probability(tr['rows']))
        for arm in ARMS:
            torch.manual_seed(seed)
            model=Head(tr['x'].shape[-1]).cuda()
            opt=torch.optim.AdamW(model.parameters(),lr=.00075)
            best=float('inf')
            for step in range(1201):
                if step%100==0:
                    with torch.no_grad():
                        delta=increment(va['field'],model(va['x']),arm)
                        sq=(delta+va['direct']-va['y']).square().mean((1,2,3,4))
                        mse=float(sq.cpu().numpy()@probability(va['rows']))
                        logs.append(dict(seed=seed,arm=arm,step=step,source_mse=mse))
                        if mse<best:
                            best=mse
                            beststep=step
                            state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
                if step==1200:break
                ids=order[step]
                opt.zero_grad(set_to_none=True)
                delta=increment(tr['field'][ids],model(tr['x'][ids]),arm)
                loss=((tr['direct'][ids]+delta-tr['y'][ids])/UNIT).square().mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),2)
                opt.step()
            torch.save(dict(model=state,step=beststep),folder/f'{arm}_{seed}.pt')
            model.load_state_dict(state)
            with torch.no_grad():
                for role,p in panels.items():
                    for i in range(0,len(p['rows']),16):
                        sl=slice(i,i+16)
                        base=p['direct'][sl]
                        q=model(p['x'][sl])
                        for tag,d in [(arm,increment(p['field'][sl],q,arm)),
                                      (arm+'_reverse',increment(p['field'][sl],-q,arm))]:
                            preds={tag:base+d}
                            if arm=='shift' and seed==42 and tag==arm:
                                preds.update({k:p[k][sl] for k in ('b','simple','direct')})
                            for name,pred in preds.items():
                                y=p['y'][sl]
                                m,l=metrics(pred,y,base)
                                diff=pred-base
                                al=(2*(y-base)*diff).mean((1,3,4))
                                en=diff.square().mean((1,3,4))
                                grad=(pred.diff(dim=-1)-y.diff(dim=-1)).square().mean((1,2,3,4))
                                m.update(spatial_x_difference_mse=grad,alignment=al.mean(1),energy=en.mean(1))
                                score=torch.stack(list(m.values()),1).cpu().numpy()
                                fs=torch.stack((l,al,en),-1).cpu().numpy()
                                for row,v,leads in zip(p['rows'][sl],score,fs):
                                    windows.append(dict(seed=seed,arm=name,split=role,**row,**dict(zip(m,v))))
                                    frames.extend((row['file'],row['origin'],row['re'],seed,name,role,t+1,*each)
                                                  for t,each in enumerate(leads))
            print(seed,arm,beststep,best,flush=True)
    pd.DataFrame(logs).to_csv(folder/'validation.csv',index=False)
    pd.DataFrame(windows).to_csv(folder/'windows.csv.gz',index=False)
    pd.DataFrame(frames,columns=['file','origin','re','seed','arm','split','lead','mse','alignment','energy']).to_csv(folder/'frames.csv.gz',index=False)
if __name__=='__main__':run()
