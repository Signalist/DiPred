"""Fit oracle parameter labels on training trajectories only; score actual fields."""
import numpy as np
import pandas as pd
import torch
from fit_state import probability
from geometry import ROOT,ROLES,baselines,panel,correction,split
from signals import summarize,design,Head

MODES=('full','compressed_history','current_forecast','external','controls')
def run():
    models=baselines()
    inputs={}
    for role in ROLES:
        p=panel(role,models)
        p['signals']=summarize(p.pop('f'))
        p['q']=torch.load(ROOT/f'oracle_{role}.pt',map_location='cuda')
        inputs[role]=p
    tr,va=inputs['fit'],inputs['source_selection']
    p=probability(tr['rows'])
    order=np.random.default_rng(42).choice(len(p),(600,12),p=p)
    stats=[]
    for mode in MODES:
        x={r:design(v['signals'],mode) for r,v in inputs.items()}
        sd,mu=torch.std_mean(x['fit'],(0,1,2,3),unbiased=False)
        x={r:(v-mu)/sd.clamp_min(.01) for r,v in x.items()}
        for base in ('b','direct'):
            for arm in ('gain','shift'):
                label=base+'_'+arm
                torch.manual_seed(42)
                model=Head(x['fit'].shape[-1]).cuda()
                opt=torch.optim.AdamW(model.parameters(),lr=.001)
                best=float('inf')
                for j in range(601):
                    if j%100==0:
                        with torch.no_grad():
                            other=model(x['source_selection'])
                            err=(other-va['q'][label]).square().mean((1,2,3,4))
                            val=float(err.cpu().numpy()@probability(va['rows']))
                            stats.append(dict(mode=mode,base=base,arm=arm,step=j,validation_q_mse=val))
                            if val<best:
                                best=val
                                saved={k:v.detach().clone() for k,v in model.state_dict().items()}
                    if j==600:break
                    ids=order[j]
                    loss=(model(x['fit'][ids])-tr['q'][label][ids]).square().mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                model.load_state_dict(saved)
                folder=ROOT/'probe'
                folder.mkdir(exist_ok=True)
                torch.save(dict(model=saved,mu=mu,sd=sd.clamp_min(.01)),folder/f'{mode}_{label}.pt')
                logs=[]
                with torch.no_grad():
                    for r,d in inputs.items():
                        indices=np.arange(len(d['rows']))
                        for ids in np.array_split(indices,max(1,len(indices)//16)):
                            q=model(x[r][ids])
                            truth=d['q'][label][ids]
                            delta=split(correction(d['field'][ids],q,arm))
                            residual=split(d['y'][ids]-d[base][ids])
                            al=(2*residual*delta).mean((-1,-2,-3))
                            energy=delta.square().mean((-1,-2,-3))
                            metrics=torch.stack((al,energy,residual.square().mean((-1,-2,-3)),
                              (q-truth).square().mean(-1),truth.square().mean(-1),
                              (q*truth).sum(-1),q.square().sum(-1)),-1).mean((2,3)).cpu().numpy()
                            for idx,leads in zip(ids,metrics):
                                row=d['rows'][idx]
                                logs.extend((r,row['file'],row['origin'],row['re'],t+1,*v) for t,v in enumerate(leads))
                pd.DataFrame(logs,columns=['split','file','origin','re','lead','alignment','energy','base_mse',
                    'q_mse','zero_q_mse','q_dot','pred_q_norm2']).to_csv(folder/f'{mode}_{label}.csv.gz',index=False)
                print(mode,label,best,flush=True)
    pd.DataFrame(stats).to_csv(ROOT/'probe_validation.csv',index=False)
if __name__=='__main__':run()
