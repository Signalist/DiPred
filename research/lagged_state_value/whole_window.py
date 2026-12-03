"""Train a minimal linear neural output layer with physical 20-lead supervision."""
import numpy as np
import pandas as pd
import torch
from experiment import ROOT,ROLES,init,folds
from readouts import models,legal
from fit_state import load_split,probability
from state_data import UNIT,pack,unpack
from evaluate import metrics

ARMS=('k1_prev','fir_prev')
@torch.no_grad()
def materialize(data,ids,env):
    output={k:[] for k in (*ARMS,'target','base','truth')}
    for ii in np.array_split(ids,max(1,int(np.ceil(len(ids)/12)))):
        envx=data['f'][ii].cuda()
        v,design=legal(envx,data['b'][ii].cuda(),*env,full=True)
        y=data['y'][ii].cuda()
        for a in ARMS:output[a].append(design[a])
        for name,x in [('target',pack((y-v)/UNIT)),('base',v),('truth',y)]:output[name].append(x)
    return {k:torch.cat(v) for k,v in output.items()}

def run():
    base,stats=init()
    corpus={role:load_split(role) for role in ROLES}
    groups=folds(corpus['fit']['rows'])
    folder=ROOT/'whole'
    folder.mkdir(exist_ok=True)
    log,windows,frames=[],[],[]
    for n,held in enumerate(groups):
        for s in (42,7):
            nets=models(n,s)
            env=(base,stats,torch.load(ROOT/f'fold{n}/stats.pt'),{a:nets[a] for a in ('fir','k1')})
            cache={}
            for role,data in corpus.items():
                ids=[i for i,r in enumerate(data['rows']) if role!='fit' or r['file'] in held]
                cache[role]=materialize(data,ids,env),[data['rows'][i] for i in ids]
            tr,rows=cache['fit']
            va,vr=cache['source_selection']
            pv=torch.tensor(probability(vr),dtype=torch.float32,device='cuda')
            order=np.random.default_rng(s).choice(len(rows),(800,12),p=probability(rows))
            weights={}
            for arm in ARMS:
                rms=tr[arm].square().mean((0,1,2,3)).clamp_min(1.e-8).sqrt()
                net=torch.nn.Linear(len(rms),32,bias=False,device='cuda')
                torch.nn.init.zeros_(net.weight)
                opt=torch.optim.AdamW(net.parameters(),lr=.0003)
                best=float('inf')
                for step in range(801):
                    if step%50==0:
                        with torch.no_grad():
                            w=net.weight.T/rms[:,None]
                            err=va[arm]@w-va['target']
                            mse=float(pv@err.square().mean((1,2,3,4)))*UNIT**2
                            log.append(dict(fold=n,seed=s,arm=arm,step=step,held=mse))
                            if mse<best:
                                best=mse
                                weights[arm]=w.clone()
                    if step==800:break
                    ii=order[step]
                    opt.zero_grad(set_to_none=True)
                    err=net(tr[arm][ii]/rms)-tr['target'][ii]
                    err.square().mean().backward()
                    opt.step()
            torch.save({k:v.cpu() for k,v in weights.items()},folder/f'heads_{n}_{s}.pt')
            for role in ROLES[1:]:
                data,rows=cache[role]
                for arm,w in weights.items():
                    with torch.no_grad():
                        pred=data['base']+UNIT*unpack(data[arm]@w)
                        met,leads=metrics(pred,data['truth'],data['base'])
                        d=pred-data['base']
                        al=(2*d*(data['truth']-data['base'])).mean((1,3,4))
                        en=d.square().mean((1,3,4))
                        ft=torch.stack((leads,al,en),-1).cpu().numpy()
                        vals=torch.stack(list(met.values()),-1).cpu().numpy()
                        for i,row in enumerate(rows):
                            meta=dict(**row,fold=n,seed=s,arm=arm,split=role)
                            windows.append(dict(**meta,mse2_20=ft[i,1:,0].mean(),**dict(zip(met,vals[i]))))
                            frames.extend(dict(**meta,lead=t+1,mse=f[0],alignment=f[1],energy=f[2]) for t,f in enumerate(ft[i]))
            del cache,tr,va,data
            print(n,s,best,flush=True)
    for name,values in [('windows',windows),('frames',frames),('training',log)]:
        pd.DataFrame(values).to_csv(folder/(name+'.csv.gz'),index=False)
if __name__=='__main__':
    run()
