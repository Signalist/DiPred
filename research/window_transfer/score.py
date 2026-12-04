"""Store the issuance before reading its label, and score every physical channel/lead."""
import sys,time
import numpy as np
import pandas as pd
import torch
from .common import *
from .predict import Session

METRICS=['mse','native','base','direction','energy','step_mse','step_native','step_base']


def statistics(z,b,base,y,h):
    z,b,base,y=map(lambda v:flat(v).double(),(z,b,base,y))
    e=y-base;d=z-base
    def dif(v):
        return v.diff(dim=2,prepend=h[:,:,-1:].double())
    q=[(y-z).square(),(y-b).square(),e.square(),2*e*d,d.square(),
       (dif(y)-dif(z)).square(),(dif(y)-dif(b)).square(),(dif(y)-dif(base)).square()]
    out=torch.stack([v.mean((-1,-2)) for v in q],-1)
    assert torch.allclose(out[...,2]-out[...,0],out[...,3]-out[...,4],atol=2e-12,rtol=1e-9)
    return out[0].cpu().numpy()


def run_arm(role,src,arm,seed,adapt=False,intervention=None,supplement=False):
    (h,b,y),ids,prev,clock=src
    tag=arm+('-A1' if adapt else '')+('-'+intervention if intervention else '')
    namespace='supplement' if supplement else 'scores'
    out=OUT/namespace/role/tag;out.mkdir(parents=True,exist_ok=True)
    saved=CACHE/('issued-supplement' if supplement else 'issued')/role/tag;saved.mkdir(parents=True,exist_ok=True)
    filename=saved/(str(seed)+'.f32')
    if (out/(str(seed)+'.csv.gz')).exists() and filename.exists() and filename.stat().st_size==len(ids)*L*32*64*2*4:
        return
    session=Session(arm,seed,adapt,intervention)
    rows=[];stats=[]
    with filename.open('wb') as handle:
        for i,(name,group,start,_) in enumerate(ids):
            if not start:session.reset()
            k=session.k;assert k*L==start
            sync();tic=time.perf_counter()
            z=session.issue(h[i:i+1],b[i:i+1],float(clock[i]))
            sync();infer_ms=(time.perf_counter()-tic)*1000
            args,base,_=session.pending
            issued=z[0].detach().cpu().contiguous()
            handle.write(issued.numpy().tobytes());handle.flush()
            row=dict(file=name,group=group,start=start,round=k+1,issue=float(clock[i]),source_start=start-L if k else -1,
                     source_issue=float(args[5][0,0]) if k else None,valid=k>0,updates=session.steps,
                     H=gpu_hash(args[0][0]),B=gpu_hash(args[1][0]),C0=gpu_hash(base[0]),issued=array_hash(issued),
                     old_B=gpu_hash(args[2][0]) if k and session.net and session.net.representation!='none' else '-',
                     old_R=gpu_hash(args[3][0]) if k and session.net and session.net.representation!='none' else '-',
                     infer_ms=infer_ms)
            # The public issue API has finished and the exact prediction has been written.
            truth=y[i:i+1]
            stats.append(statistics(z,b[i:i+1],base,truth,args[0]))
            sync();tic=time.perf_counter();session.reveal(truth);sync()
            row.update(reveal_ms=(time.perf_counter()-tic)*1000,updates_after=session.steps,
                       revealed_frames=start+L,label=gpu_hash(session.prev[1][0]))
            rows.append(row)
    np.savez_compressed(out/(str(seed)+'.npz'),metrics=METRICS,v=np.stack(stats))
    pd.DataFrame(rows).to_csv(out/(str(seed)+'.csv.gz'),index=False)
    print(role,tag,seed,len(ids),flush=True)


def run(roles):
    lock=read_json(OUT/'freeze.json')
    for p,sha in lock['weights'].items():assert digest(OUT/p)==sha
    for role in roles:
        src=stream(role)
        for seed in SEEDS:
            for arm in ['C0','Native','hold','motion']+lock['arms']:run_arm(role,src,arm,seed)
            for arm in ('PD','PF','GD','GF'):
                run_arm(role,src,arm,seed,intervention='zero')
            for intervention in ('reverse','bias','early','late'):
                run_arm(role,src,'GF',seed,intervention=intervention)
            for arm in ('latent','linear','single'):
                run_arm(role,src,arm,seed,intervention='noendpoint')
            if lock['allow_A1']:
                for arm in ('none','always','GF','latent','single','two'):
                    run_arm(role,src,arm,seed,adapt=True)
                if 'four' in lock['arms']:run_arm(role,src,'four',seed,adapt=True)

if __name__=='__main__':setup();run(sys.argv[1:])
