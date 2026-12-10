"""Use an independently supervised 8-to-12 predictor as a frozen input, never a target."""
import numpy as np
import pandas as pd
import torch
from torch import nn
from fit_state import device,probability
from fit_wave import data
from wave_model import ROOT,UNIT,restore
from evaluate import metrics

ARMS=('history','fixed','local','amplitude')
from wave_transfer_model import Transfer,inputs

@torch.no_grad()
def frozen_features(raw,arm,seed):
    args,y,rows=raw
    x,b,v=args
    net=restore('prefix','fixed' if arm=='fixed' else 'local',seed)
    chunks=[]
    for k in range(0,len(x),12):
        ix=slice(k,k+12)
        past=x[ix]
        w=net(past[:,:,-8:])
        chunks.append(inputs(past,b[ix],v[ix],w,arm))
    return torch.cat(chunks),v,y,rows

def main():
    device()
    raw={r:data(r,'future') for r in ('fit','source_selection','development','historical')}
    windows,frames=[],[]
    for seed in (42,7,109):
        for arm in ARMS:
            tr,v,y,rows=frozen_features(raw['fit'],arm,seed)
            vx,vv,vy,vrows=frozen_features(raw['source_selection'],arm,seed)
            weight=torch.tensor(probability(vrows),dtype=torch.float32,device='cuda')
            torch.manual_seed(seed)
            net=Transfer().cuda()
            opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
            order=np.random.default_rng(seed).choice(len(rows),(900,8),p=probability(rows))
            logs=[]
            best=float('inf')
            path=ROOT/f'transfer_{arm}_{seed}.pt'
            for j in range(901):
                row=dict(step=j)
                if j%75==0:
                    with torch.no_grad():
                        d=torch.cat([net(chunk) for chunk in vx.split(8)])
                        if j==0: assert d.abs().max()==0
                        row['val']=(weight@(vv+d-vy).square().mean((1,2,3,4))).item()
                        if row['val']<best:
                            best=row['val']
                            torch.save(dict(state=net.state_dict(),step=j),path)
                if j<900:
                    ix=order[j]
                    opt.zero_grad(set_to_none=True)
                    loss=((v[ix]+net(tr[ix])-y[ix])/UNIT).square().mean()
                    loss.backward()
                    row.update(train=loss.item()*UNIT**2,grad=float(torch.nn.utils.clip_grad_norm_(net.parameters(),2)))
                    opt.step()
                logs.append(row)
            pd.DataFrame(logs).to_csv(ROOT/f'transfer_{arm}_{seed}_train.csv.gz',index=False)
            del tr
            net.load_state_dict(torch.load(path)['state'])
            with torch.no_grad():
                for role in ('source_selection','development','historical'):
                    z,base,target,meta=(vx,vv,vy,vrows) if role=='source_selection' else frozen_features(raw[role],arm,seed)
                    pred=base+torch.cat([net(part) for part in z.split(8)])
                    stats,leads=metrics(pred,target,base)
                    vals=torch.stack(list(stats.values()),1).cpu().numpy()
                    for row,vv0,seq in zip(meta,vals,leads.cpu().numpy()):
                        ids=dict(split=role,**row,arm=arm,seed=seed)
                        windows.append(dict(**ids,**dict(zip(stats,vv0))))
                        frames.extend(dict(**ids,lead=j+1,mse=m) for j,m in enumerate(seq))
            print(arm,seed,best,flush=True)
    table=pd.DataFrame(windows)
    table.to_csv(ROOT/'transfer_windows.csv.gz',index=False)
    pd.DataFrame(frames).to_csv(ROOT/'transfer_frames.csv.gz',index=False)
    files=table.groupby(['split','arm','file'])[['mse','early','late','within','mean_field']].mean()
    files.to_csv(ROOT/'transfer_files.csv')
    files.groupby(['split','arm']).mean().to_csv(ROOT/'transfer_means.csv')
if __name__=='__main__':
    main()
