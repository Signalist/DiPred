"""Use only reconstruction of already observed residuals to lock time, step and resource budget."""
import math
import pandas as pd
import torch
from .data import HERE,RESULT,OUT,SEEDS,Source,configure,digest,groups,load_model,read,save
from .sampler import now,physical_loss,start

@torch.no_grad()
def pilot(level,z,step,iterations):
    start_time=now(z.device)
    loss=physical_loss(level.read(z)[0],level.target)
    first=loss.clone()
    for _ in range(iterations):
        with torch.enable_grad():
            v=z.detach().requires_grad_(True)
            p,_=level.read(v)
            g=torch.autograd.grad(physical_loss(p,level.target).sum(),v)[0]
        rms=g.double().square().flatten(1).mean(1).sqrt().clamp_min(1e-300)
        direction=(g.double()/rms.view(-1,1,1,1,1)).float()
        pending=torch.ones(len(z),device=z.device,dtype=torch.bool)
        for b in range(13):
            trial=z-(step/2**b)*direction
            p,_=level.read(trial)
            err=physical_loss(p,level.target)
            accept=pending & (err<loss)
            z=torch.where(accept.view(-1,1,1,1,1),trial,z)
            loss=torch.where(accept,err,loss)
            pending &= ~accept
            if not pending.any():break
    return first,loss,(now(z.device)-start_time)/iterations

def main():
    configure()
    fixed=read(OUT/'fixed-lock.json');rows=[];replays=[]
    origin,n,files=next(groups('selection'))
    assert len(files)==5
    for seed in SEEDS:
        m=load_model(seed)
        with Source('selection',seed).open(files) as src:
            for j in (1,n//2,n-1):
                h=src.observed(origin+20*j);src.history(h,j,origin)
                prev,b=src.issued(j-1,'raw'),src.issued(j,'raw')
                for t in (.0625,.125):
                    level,z,old,_=start(m,h,prev,b,files,j,seed,fixed,t)
                    for name,out in [('ts1',b+old[:len(files)]),('ts4',b+old.reshape(4,len(files),*b.shape[1:]).mean(0))]:
                        archived=src.issued(j,name)
                        torch.testing.assert_close(out,archived,atol=2e-6,rtol=1e-6)
                        replays.append(dict(seed=seed,window=j+1,arm=name,t=t,max_abs=float((out-archived).abs().max())))
                    for step in (.0625,.25,1.):
                        before,after,cost=pilot(level,z,step,12)
                        for i,(a,c) in enumerate(zip(before.tolist(),after.tolist())):
                            rows.append(dict(seed=seed,file=files[i%len(files)],draw=i//len(files),window=j+1,
                                             t=t,step=step,before=a,after=c,sec_per_batch_update=cost))
    RESULT.mkdir(exist_ok=True)
    frame=pd.DataFrame(rows)
    frame.to_csv(RESULT/'source-probes.csv.gz',index=False)
    pd.DataFrame(replays).to_csv(RESULT/'original-replay.csv',index=False)
    score=frame.groupby(['t','step','file']).after.mean().groupby(['t','step']).mean()
    t,step=score.idxmin()
    subset=frame[(frame.t==t)&(frame.step==step)]
    seconds=subset.sec_per_batch_update.median()
    cap=max(32,min(512,int(4./seconds)))
    names=['fixed-lock.json']+[f'{kind}-{s}.pt' for s in SEEDS for kind in ('b1','ts')]
    save(HERE/'settings.json',dict(source_commit='92b38126ec04c409d4ef6a1bc0c090f3fc13a0f9',
        old={p:digest(OUT/p) for p in names},fixed={k:fixed[k] for k in ('steps','gain','draws')},
        low_time=t,sigma=math.sin(t*math.acos(.01)),step=step,max_backtracks=12,max_updates=cap,
        choice='Minimum equal-file physical past MSE after 12 diagnostic updates, 5 source files, 3 windows, 3 frozen seeds and 4 paired draws. No future scores.',
        budget='4 seconds divided by median measured source batch update time, bounded to [32,512] accepted updates. Budget exhaustion is a miss.',
        eligible='All warm windows following a raw publication, original fixed protocol, same files and original noise seeds. Cold windows have no true past residual and are counted separately.',
        primary='locked12; reached draws paired separately against low-no-update and original fixed endpoint. For ensembles require all four to pass. Also report unconditional counts and results for misses.',
        baseline='Published same-protocol three-layer B1 quoted verbatim; also replay original pre-B1 Simple Residual as a separate frozen comparator if weights differ.',
        source_initial_mse_quantiles={str(q):float(subset.before.quantile(q)) for q in (0,.25,.5,.75,1)},
        source_after12_mse_quantiles={str(q):float(subset.after.quantile(q)) for q in (0,.25,.5,.75,1)}))
    print(read(HERE/'settings.json'))
if __name__=='__main__':main()
