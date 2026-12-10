import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from utility_scope.score_panel import ROOT
from expanded import HERE,CACHE,iterate
from reverse_net import Reverse,training_pair
from seven_bank import prepare
from fit_state import device
from state_data import file_hash

def assemble(role):
    if role in ('train','valid'):
        chunks=list(iterate(role));return torch.cat([d['x'] for d,r in chunks]),sum((r for d,r in chunks),[])
    data=prepare(role);return data['x'],data['rows']

def rates(rows):
    t=pd.DataFrame(rows);w=1/(t.groupby(['domain','file']).origin.transform('size')*t.groupby('domain').file.transform('nunique'))
    return (w/w.sum()).to_numpy()
@torch.no_grad()
def assess(model,x,rows):
    vals=[]
    for z in x.split(12):
        q,y=training_pair(z.cuda());p=model(q);static=q[:,:,:1]-y
        fun=lambda f:f.square().flatten(1).mean(1)
        vals+=torch.stack([fun(p-y),fun(static),fun(p[:,:,:4]-y[:,:,:4]),fun(p[:,:,-4:]-y[:,:,-4:])],1).tolist()
    df=pd.DataFrame(rows);df[['mse','persistence','distant4','near4']]=vals
    tab=df.groupby(['domain','file'])[['mse','persistence']].mean().groupby('domain').mean()
    return float((tab.mse/tab.persistence).mean()),df
def run(track,steps):
    device();torch.manual_seed(42);rng=np.random.default_rng(42);net=Reverse().cuda()
    tr=['fit','sim_fit'];val=['source_selection','sim_validation']
    if track=='expanded':tr+=['train'];val+=['valid']
    pack={r:assemble(r) for r in tr+val};probs={r:rates(pack[r][1]) for r in tr}
    opt=torch.optim.AdamW(net.parameters(),lr=.001);best=np.inf;logs=[]
    for it in range(steps+1):
        rec=dict(step=it)
        if it%150==0 or it==steps:
            reports=[assess(net,*pack[r]) for r in val]
            c=np.mean(np.log([max(s,1e-8) for s,d in reports]));rec['validation']=c
            if c<best:
                best=c;torch.save(net.state_dict(),HERE/f'reverse_{track}.pt')
                pd.concat([d.assign(role=r) for (_,d),r in zip(reports,val)]).to_csv(HERE/f'reverse_{track}_validation.csv',index=False)
        if it<steps:
            losses=[]
            for r in tr:
                ix=rng.choice(len(probs[r]),5,p=probs[r]);x=pack[r][0][ix].cuda()
                q,y=training_pair(x);p=net(q);e=(p-y).square().flatten(1).mean(1)
                scale=(q[:,:,:1]-y).square().flatten(1).mean(1).detach().clamp_min(1e-8)
                losses.append((e/scale).mean())
            loss=torch.stack(losses).mean();opt.zero_grad();loss.backward()
            rec['grad']=float(torch.nn.utils.clip_grad_norm_(net.parameters(),3));rec['loss']=float(loss)
            opt.param_groups[0]['lr']=.001 if it<steps*.67 else .00025;opt.step()
        logs.append(rec)
        if it%150==0:print(track,it,rec.get('validation'),flush=True)
    pd.DataFrame(logs).to_csv(HERE/f'reverse_{track}_curve.csv',index=False)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('track',choices=['wake','expanded']);a.add_argument('--steps',type=int,default=1500);args=a.parse_args();run(args.track,args.steps)
