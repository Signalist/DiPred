"""Offline first-crossing readouts. The waveform forecasters remain frozen."""
import json
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from fit_state import device,probability
from fit_wave import data
from score_wave import bounds,first_cross,counts
from wave_model import ROOT,restore

@torch.no_grad()
def pack(raw,source,floor,seed):
    (x,),y,rows=raw
    mean,band=bounds(x,floor)
    anchor=x[:,:,-1:]-mean
    valid=(anchor.abs()>=band).squeeze(2)
    true=first_cross(y-mean,anchor.sign(),band)
    base=torch.cat([((x-mean)/band).flatten(1,2).clamp(-20,20),mean.squeeze(2)/.1,band.squeeze(2)/.02],1)
    if source=='history':
        extra=torch.zeros_like(x[:,:,:1]).expand(-1,-1,12,-1,-1)
    else:
        net=restore('prefix',source,seed)
        pred=torch.cat([net(part) for part in x.split(8)])
        extra=((pred-mean)/band).clamp(-20,20)
    return torch.cat([base,extra.flatten(1,2)],1),true,valid,rows

def decode(net,x):
    return net(x).reshape(len(x),2,13,32,64)

def nll(logits,true):
    return F.cross_entropy(logits.transpose(1,2),true-1,reduction='none')

@torch.no_grad()
def score(net,raw,arm,seed,role):
    x,true,valid,rows=raw
    out=[]
    for i in range(0,len(x),8):
        j=slice(i,i+8)
        logits=decode(net,x[j])
        probs=logits.softmax(2)
        event=probs[:,:,:12]
        pad=F.pad(event,(0,0,0,0,1,1))
        mass=pad[:,:,:12]+event+pad[:,:,2:]
        times=torch.where(probs[:,:,12]<.5,mass.argmax(2)+1,13)
        stats=counts(times,true[j],valid[j][:,:,None],12)
        w=valid[j].float()
        stats['nll']=(nll(logits,true[j])*w).sum((1,2,3))/w.sum((1,2,3))
        stats['brier']=((1-probs[:,:,12]-(true[j]<=12).float()).square()*w).sum((1,2,3))/w.sum((1,2,3))
        for row,vals in zip(rows[j],torch.stack(list(stats.values()),1).cpu().numpy()):
            out.append(dict(split=role,arm=arm,seed=seed,**row,**dict(zip(stats,vals))))
    return out

def main():
    device()
    floor=torch.tensor(json.loads((ROOT/'prefix_band.json').read_text()),device='cuda')[None,:,None,None,None]
    raw={r:data(r,'prefix') for r in ('fit','source_selection','development','historical')}
    output=[]
    for seed in (42,7,109):
        for arm in ('history','fixed','local'):
            tr=pack(raw['fit'],arm,floor,seed)
            va=pack(raw['source_selection'],arm,floor,seed)
            torch.manual_seed(seed)
            net=nn.Sequential(nn.Conv2d(tr[0].size(1),32,1),nn.SiLU(),nn.Conv2d(32,26,1)).cuda()
            opt=torch.optim.AdamW(net.parameters(),lr=.002)
            order=np.random.default_rng(seed).choice(len(tr[0]),(750,8),p=probability(tr[3]))
            weights=probability(va[3])
            best=float('inf')
            logs=[]
            path=ROOT/f'probe_{arm}_{seed}.pt'
            for step in range(751):
                row=dict(step=step)
                if step%75==0:
                    vals=score(net,va,arm,seed,'source_selection')
                    val=weights@np.asarray([v['nll'] for v in vals])
                    row['val_nll']=val
                    if val<best:
                        best=val
                        torch.save(dict(step=step,state=net.state_dict()),path)
                if step<750:
                    ix=order[step]
                    loss=nll(decode(net,tr[0][ix]),tr[1][ix])
                    w=tr[2][ix]
                    loss=(loss*w).sum((1,2,3)).div(w.sum((1,2,3))).mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    row['train_nll']=loss.item()
                logs.append(row)
            pd.DataFrame(logs).to_csv(ROOT/f'probe_{arm}_{seed}_train.csv.gz',index=False)
            net.load_state_dict(torch.load(path)['state'])
            for role in ('source_selection','development','historical'):
                dataset=va if role=='source_selection' else pack(raw[role],arm,floor,seed)
                output.extend(score(net,dataset,arm,seed,role))
            print(arm,seed,best,flush=True)
    df=pd.DataFrame(output)
    df.to_csv(ROOT/'probe_windows.csv.gz',index=False)
    g=df.groupby(['split','arm','file'])[['timely','true_events','alarms','nll','brier']].mean()
    g['f1']=2*g.timely/(g.true_events+g.alarms)
    g.to_csv(ROOT/'probe_files.csv')
    g.groupby(['split','arm']).mean().to_csv(ROOT/'probe_means.csv')
if __name__=='__main__':
    main()
