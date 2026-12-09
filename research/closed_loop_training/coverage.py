"""Train on paired reachable prefixes with identical targets and deployment. No teacher restart."""
import argparse
import numpy as np
import pandas as pd
import torch
from .core import Endpoints, OUT, cases, network, step, UNIT, dump, sha
from .train import validation,duration
from .diagnostics import rms

def fit(seed,mode):
    ep=Endpoints()
    uv,rows=cases('fit');val,_=cases('selection')
    m=network('direct',seed)
    opt=torch.optim.AdamW(m.parameters(),lr=.0006)
    rng=np.random.RandomState(42)
    log=[];curves=[];elapsed=0.;calls=0;peak=0
    name=f'A-corr-direct-{mode}-s{seed}-n64-h2-allfit'
    for it in range(64):
        ids=rng.choice(len(uv),2,replace=False)
        j0=rng.randint(1,8)
        begin=duration();ep.calls=0;torch.cuda.reset_peak_memory_stats()
        seq=uv[ids].cuda();x=h=seq[:,:,:20].contiguous();r=torch.zeros_like(h)
        with torch.no_grad():
            for j in range(j0):
                p,b,s=step(ep,m,'corr',x,h,r,j)
                h,r=p,p-b
            # Fork two attainable histories after the last warm-up publication.
            alt=b if mode=='pulsefit' else p
            displacement=float(rms(p-alt).mean())
            h=torch.cat([p,alt])
            r=torch.cat([p-b,alt-b])
            x=x.repeat(2,1,1,1,1)
        ls=[]
        for j in range(j0,j0+2):
            p,b,s=step(ep,m,'corr',x,h.detach(),r.detach(),j)
            y=seq[:,:,20*j+20:20*j+40].repeat(2,1,1,1,1)
            ls.append(((p-y)/UNIT).square().mean())
            h,r=p,p-b
        opt.zero_grad(set_to_none=True)
        loss=torch.stack(ls).mean();loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(m.parameters(),3.,error_if_nonfinite=True)
        opt.step();elapsed+=duration()-begin;calls+=ep.calls
        peak=max(peak,torch.cuda.max_memory_allocated())
        log.append(dict(update=it+1,loss=float(loss),gradient_norm=float(norm),first_block=j0+1,
                        file1=rows[ids[0]]['file'],file2=rows[ids[1]]['file'],prefix_displacement=displacement))
        if it+1 in (16,32,64):
            curves.append(dict(update=it+1,**validation(ep,m,'A','corr',val,None)))
    path=OUT/(name+'.pt');torch.save(m.state_dict(),path)
    dump(OUT/(name+'.json'),dict(name=name,protocol='A',anchor='corr',kind='direct',regime=mode,seed=seed,
        steps=64,horizon=2,no_action=False,spatial=False,wide=True,source_indices=list(range(41)),targets=512,
        unique_physical_targets=256,params=sum(p.numel() for p in m.parameters()),training_native_samples=calls,
        cache_native_samples=0,training_seconds=elapsed,peak_MiB=peak/2**20,weight_sha=sha(path),curves=curves))
    pd.DataFrame(log).to_csv(OUT/(name+'-loss.csv'),index=False)
    print(name,curves[-1],flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--seeds',nargs='+',type=int,default=[42])
    for seed in ap.parse_args().seeds:
        for mode in ('pairedclean','pulsefit'):fit(seed,mode)
