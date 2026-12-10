import argparse
import json

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from state_data import HERE, OUT, UNIT, pack, unpack
from fit_state import device, load_split, normalize, restored, path

BASE='direct_long'
SEEDS=(42,7,109)
def power(x):
    return x.square().mean((1,2,3,4))

def metrics(pred,y,base):
    error=pred-y
    mean=error.mean(2,keepdim=True)
    p=pred-pred.mean(2,keepdim=True)
    q=y-y.mean(2,keepdim=True)
    d=pred-base
    dm=d.mean(2,keepdim=True)
    fluct=base-base.mean(2,keepdim=True)
    amp=fluct*((d-dm)*fluct).sum((1,3,4),keepdim=True)/fluct.square().sum((1,3,4),keepdim=True).clamp_min(1.e-24)
    # These signed inner products add exactly to baseline MSE minus forecast MSE.
    direction=y-base+y-pred
    features=dict(mse=power(error),mean_field=power(mean),within=power(error-mean),
        lag1=power(error[:,:,1:]-error[:,:,:-1]),lag4=power(error[:,:,4:]-error[:,:,:-4]),
        pred_fluct=power(p),true_fluct=power(q),fluct_corr=(p*q).mean((1,2,3,4))/(power(p)*power(q)).sqrt().clamp_min(1.e-20),
        delta_power=power(d),mean_credit=(dm*direction).mean((1,2,3,4)),
        amplitude_credit=(amp*direction).mean((1,2,3,4)),shape_credit=((d-dm-amp)*direction).mean((1,2,3,4)))
    leads=error.square().mean((1,3,4))
    features.update(first=leads[:,0],early=leads[:,:5].mean(1),late=leads[:,-5:].mean(1))
    return features,leads

@torch.inference_mode()
def run(arms, extended=False):
    device()
    stats=torch.load(HERE/'weights/normalization.pt',map_location='cuda')
    direct=restored(BASE,42)
    simple=restored('simple_fit',42)
    models={(a,s):restored(a,s) for s in SEEDS for a in arms}
    if extended:
        from spatial_state import network
        for a in ('fir','k1','k4'):
            for s in SEEDS:
                net=network(a).cuda().eval()
                packet=torch.load(HERE/'budget_extension'/'weights'/path(a,s).name,map_location='cuda')
                net.load_state_dict(packet['model'])
                models[a+'_3600',s]=net
    scores,leads=[],[]
    for role in ['source_selection','development','historical']:
        data=load_split(role)
        features=normalize(data,stats)
        for i in range(0,len(features),4):
            block=slice(i,i+4)
            x=features[block]
            b,y=data['b'][block].cuda(),data['y'][block].cuda()
            base=b+UNIT*unpack(direct(x)[0])
            preds={('native',0):b,('direct',42):base,('linear',0):data['linear'][block].cuda(),
                   ('simple_archive',42):data['simple'][block].cuda(),('simple_fit',42):b+UNIT*unpack(simple(x)[0])}
            for (a,s),net in models.items():
                preds[a,s]=base+UNIT*unpack(net(x)[0])
                if a in ('k1','k4'):
                    for change in ('reset','mismatch','zero_initial'):
                        preds[a+'_'+change,s]=base+UNIT*unpack(net(x,change)[0])
            for (arm,seed),pred in preds.items():
                met,ts=metrics(pred,y,base)
                values=torch.stack(list(met.values()),1).cpu().numpy()
                ts=ts.cpu().numpy()
                for j,row in enumerate(data['rows'][block]):
                    meta=dict(split=role,arm=arm,seed=seed,**row)
                    scores.append(dict(**meta,**dict(zip(met,values[j]))))
                    leads.extend(dict(**meta,lead=t+1,mse=float(m)) for t,m in enumerate(ts[j]))
    windows=pd.DataFrame(scores)
    raw=pd.DataFrame(leads)
    windows.to_csv(OUT/'windows.csv.gz',index=False)
    raw.to_csv(OUT/'lead_raw.csv.gz',index=False)
    summarize(windows,raw,arms)

def summarize(windows,raw,arms):
    ids=['split','arm','seed','file']
    metrics=list(windows.columns[windows.columns.get_loc('mse'):])
    ts=windows.groupby(ids)[metrics].mean()
    ts.to_csv(OUT/'trajectory_seed.csv')
    trajectories=ts.groupby(['split','arm','file']).mean()
    trajectories.groupby(['split','arm']).mean().to_csv(OUT/'summary.csv')
    pairs=[]
    for role,frame in trajectories.groupby(level='split'):
        rng=np.random.default_rng(281)
        keys=sorted(set(frame.index.get_level_values('file')))
        draws=rng.integers(len(keys),size=(5000,len(keys)))
        for a in sorted(set(windows.arm)):
            for ref in ['native','simple_fit','linear','direct','fir','removed','k1','k4','fir_center','fir_3600']:
                if a==ref or ref not in set(windows.arm): continue
                A=frame.xs(a,level='arm').droplevel('split').loc[keys]
                B=frame.xs(ref,level='arm').droplevel('split').loc[keys]
                for metric in ['mse','first','early','late','within','lag1','lag4','mean_field']:
                    v,u=A[metric].to_numpy(),B[metric].to_numpy()
                    sample=(1-v[draws].mean(1)/u[draws].mean(1))*100.
                    lo,hi=np.percentile(sample,[2.5,97.5])
                    pairs.append(dict(split=role,arm=a,reference=ref,metric=metric,gain=100*(1-v.mean()/u.mean()),
                                      lo=lo,hi=hi,better=int((v<u).sum()),n=len(keys)))
    pd.DataFrame(pairs).to_csv(OUT/'paired.csv',index=False)
    leads=raw.groupby(['split','arm','file','lead']).mse.mean().groupby(['split','arm','lead']).mean().reset_index()
    leads.to_csv(OUT/'lead_mean.csv',index=False)
    for role,frame in leads.groupby('split'):
        w=frame.pivot(index='lead',columns='arm',values='mse')
        assert list(w.index)==list(range(1,21))
        for metric in ['mse','correction']:
            fig,ax=plt.subplots(figsize=(10,4))
            for a in ['native','simple_fit','direct','linear','fir','k1','k4']:
                if a in w:
                    y=w[a] if metric=='mse' else 100*(1-w[a]/w.native)
                    ax.plot(w.index,y,'o-',markersize=2,label=a,linewidth=1.5)
            ax.set(xlim=(1,20),xticks=[1,5,10,15,20],xlabel='Physical forecast frame',
                   ylabel='Physical velocity MSE' if metric=='mse' else 'MSE reduction vs Native (%)',title=role.replace('_',' '))
            ax.legend(ncol=4,fontsize=8)
            ax.grid(alpha=.25)
            fig.tight_layout()
            fig.savefig(OUT/f'{role}_{metric}.png',dpi=150)
            plt.close(fig)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--arms',nargs='+',default=['fir','k1','k4','removed','k1_detach','k4_detach','fir_center','k1_center'])
    parser.add_argument('--extended',action='store_true')
    args=parser.parse_args()
    run(args.arms,args.extended)

