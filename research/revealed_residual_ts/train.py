"""Train on adjacent truth-refreshed windows. Select only on five independent source files."""
import time
import numpy as np
import pandas as pd
import torch
from .data import CFG,HERE,OUT,configure,digest,json,pairs,records,layout,write_json
from .model import Corrector,generator,noise_seed,noises,selected

KINDS=('b1','direct','ts','none','mean','equiv')
def draw_noise(role,seed,draw):
    vals=[]
    for row in records(role):
        _,n=layout(role,row)
        vals += [noises((1,2,20,32,64),noise_seed(row['file'],k,draw,seed)) for k in range(1,n)]
    return tuple(torch.cat(v) for v in zip(*vals))

@torch.no_grad()
def predict(model,data,noise=None,steps=2,gain=0.):
    h,previous,b,_=data
    if noise is None:return torch.cat([model.direct(*batch) for batch in zip(h.split(12),previous.split(12),b.split(12))])
    out=[]
    for i in range(0,len(h),12):
        sl=slice(i,i+12)
        v,_=model.draw(h[sl],previous[sl],b[sl],tuple(z[sl] for z in noise),steps,gain)
        out.append(v)
    return torch.cat(out)

def mse(d,data):
    return float((d-(data[3]-data[2])).square().mean())

def fit_arm(kind,seed,data,val,scale,noise):
    path=OUT/f'{kind}-{seed}.pt';log=OUT/f'train-{kind}-{seed}.csv'
    snapdir=OUT/'checkpoints'
    snapdir.mkdir(exist_ok=True)
    if path.exists() and log.exists() and (kind!='ts' or (snapdir/f'ts-{seed}-600.pt').exists()):return
    torch.manual_seed(seed)
    model=Corrector(kind,seed,scale);head=model.base if kind=='b1' else model.net
    opt=torch.optim.AdamW(head.parameters(),lr=.0004 if kind=='b1' else .0008,weight_decay=.0001)
    rng=np.random.default_rng(2001+seed);g=generator(7001+seed);best=float('inf');trace=[]
    torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
    for i in range(601):
        if i%150==0:
            d=predict(model,val,noise if kind=='ts' else None)
            score=mse(d,val)
            trace.append(dict(step=i,validation=score,seconds=time.perf_counter()-start,
                              peak_bytes=torch.cuda.max_memory_allocated(),parameters=sum(p.numel() for p in head.parameters())))
            if kind=='ts':
                torch.save(dict(model=head.state_dict(),scale=scale,step=i,score=score),snapdir/f'ts-{seed}-{i}.pt')
            if score<best:
                best=score;torch.save(dict(model=head.state_dict(),scale=scale,step=i,score=score),path)
        if i==600:break
        if i==400:
            for group in opt.param_groups:group['lr']*=.4
        ix=torch.as_tensor(rng.integers(len(data[0]),size=12),device='cuda')
        opt.zero_grad(set_to_none=True)
        loss=model.loss(*(v[ix] for v in data),g)
        loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),1,error_if_nonfinite=True);opt.step()
    pd.DataFrame(trace).to_csv(log,index=False)
    print(seed,kind,best,trace[-1]['seconds'],flush=True)

def candidate_grid(seed,data):
    path=OUT/f'candidate-grid-{seed}.csv'
    if path.exists():return
    weights=OUT/'checkpoints'
    model=selected('ts',seed);rows=[]
    banks=[draw_noise('selection',seed,j) for j in range(4)]
    for step in (0,150,300,450,600):
        model.net.load_state_dict(torch.load(weights/f'ts-{seed}-{step}.pt')['model'])
        for steps in (2,4):
            samples=[predict(model,data,bank,steps) for bank in banks]
            for draws in (1,4):
                rows.append(dict(seed=seed,checkpoint=step,steps=steps,draws=draws,
                                 mse=mse(torch.stack(samples[:draws]).mean(0),data)))
    pd.DataFrame(rows).to_csv(path,index=False)

def main():
    configure()
    fit=pairs('fit');val=pairs('selection')
    scale=(fit[3]-fit[2]).square().mean().sqrt().item()
    for seed in CFG['seeds']:
        noise=draw_noise('selection',seed,0)
        for kind in KINDS:fit_arm(kind,seed,fit,val,scale,noise)
        candidate_grid(seed,val)
        print('Source complete',seed,flush=True)
    grid=pd.concat([pd.read_csv(OUT/f'candidate-grid-{s}.csv') for s in CFG['seeds']],ignore_index=True)
    positive=grid[grid.checkpoint>0]
    winners=positive.loc[positive.groupby(['seed','steps','draws']).mse.idxmin()]
    best=winners.groupby(['steps','draws']).mse.mean().idxmin()
    steps,draws=map(int,best)
    chosen=winners[(winners.steps==steps)&(winners.draws==draws)]
    rows=[]
    import shutil
    for _,row in chosen.iterrows():
        seed=int(row.seed);checkpoint=int(row.checkpoint)
        shutil.copyfile(OUT/'checkpoints'/f'ts-{seed}-{checkpoint}.pt',OUT/f'ts-{seed}.pt')
        model=selected('ts',seed)
        banks=[draw_noise('selection',seed,i) for i in range(4)]
        for gain in (0.,.05,.2):
            samples=[predict(model,val,nz,steps,gain) for nz in banks]
            for nd in (1,4):
                rows.append(dict(seed=seed,steps=steps,draws=nd,gain=gain,
                                 mse=mse(torch.stack(samples[:nd]).mean(0),val)))
    guided=pd.DataFrame(rows);guided.to_csv(OUT/'guidance-grid.csv',index=False)
    scores=guided[guided.draws==draws].groupby('gain').mse.mean()
    write_json(OUT/'fixed-lock.json',dict(steps=steps,draws=draws,gain=float(scores.idxmin()),
        positive_gain=float(scores[scores.index>0].idxmin()),scale=scale,protocol=digest(HERE/'protocol.json'),
        amendment=digest(HERE/'sampler-selection.json'),chosen={str(int(r.seed)):int(r.checkpoint) for _,r in chosen.iterrows()},
        zero_eligible=grid.loc[grid.groupby('seed').mse.idxmin()].to_dict('records'),
        weights={str(p.relative_to(OUT)):digest(p) for p in sorted(OUT.rglob('*.pt'))}))
if __name__=='__main__':main()
