"""Matched rapid MSE fits for the registered causal features."""
import argparse
from time import perf_counter
import numpy as np
import torch
from research.corrector_autonomous_exploration.training import archive,metrics
from research.corrector_boundary_access.model import network
from research.corrector_cross_window_spacetime.weights import load_archived
from research.corrector_residual_feedback.data import write_tensor
from research.corrector_residual_feedback.fit import seed
from research.corrector_residual_feedback.model import base,encode,predict
from research.corrector_residual_feedback.run import references
from research.corrector_spacetime_optimization.fit import random_state,restore
from research.corrector_window_study.data import tensor_sha
from .data import CACHE,OUT,ROOT,atomic_json,dev,previous,quick,read_json,sha,subject,write
from .motion import fields

ARMS=('Motion','Phase','MotionPhase')
STEPS=(250,500,1000,1500,2000)
INITIAL_UPDATES=15000


def extras(data):
    spread=[]
    offset=[]
    for x,p,prev in zip(data.x.split(12),data.p.split(12),data.previous_p.split(12)):
        f=fields(x,p,x-prev)
        spread.append(f['motion'])
        offset.append(f['phase'])
    return torch.cat(spread),torch.cat(offset)


def input_fields(data,s,arm,extras_,h=None):
    history=data.x.double()-data.previous_p.double() if h is None else h
    a,b=extras_
    return encode(base(data.x,data.p,s.norm),(history,a,b),(1,int('Motion' in arm),int('Phase' in arm)),s.scale)


def score(net,z,data,scale,control):
    prediction=predict(net,z,scale)
    m,tracks=metrics(data,prediction)
    ref,reftracks=control
    return dict(**m,reference=ref['mse'],gain_pct=100*(1-m['mse']/ref['mse']),
                tracks_won=sum(tracks[f]<reftracks[f] for f in tracks),by_track=tracks)


def run(arms,terminal):
    assert not (OUT/'FROZEN.json').exists()
    started=perf_counter()
    s=subject()
    train=s.get('train')[0]
    _,ext=dev(s)
    rapid=quick(ext)
    del ext
    tx,dx=extras(train),extras(rapid)
    target=(train.y-train.p)/s.scale
    local=input_fields(rapid,s,'Local',dx)
    controls={}
    for k in STEPS:
        row=archive('R-local_MSE',k)
        controls[k]=metrics(rapid,predict(load_archived(row,local.device),local,s.scale))
    schedule=s.schedule.to(target.device)
    schedule_id=tensor_sha(schedule)
    restore_seconds=perf_counter()-started
    for arm in arms:
        assert arm in ARMS
        receipt=OUT/f'fit_{arm}.json'
        key=CACHE/f'{arm}_state.pt'
        if receipt.exists() and read_json(receipt)['updates']==terminal:
            continue
        other=sum(read_json(p)['updates'] for p in OUT.glob('fit_*.json') if p!=receipt)
        assert INITIAL_UPDATES+other+terminal<=24000
        seed()
        net=network(references()[2],target.device)
        opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.00001)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=5999,eta_min=1e-6)
        zz=input_fields(train,s,arm,tx)
        zdev=input_fields(rapid,s,arm,dx)
        ident=tensor_sha(zz)
        start,elapsed,rows=0,0.,[]
        if key.exists():
            state=torch.load(key,map_location='cpu',weights_only=False)
            assert state['input_sha']==ident and state['schedule_sha']==schedule_id
            restore(net,opt,sched,state)
            start,elapsed,rows=state['step'],state['elapsed'],state['rows']
        assert start<=terminal
        tic=perf_counter()
        stats=[]
        for step in range(start+1,terminal+1):
            ix=schedule[step-1]
            opt.zero_grad(set_to_none=True)
            r=net(zz[ix])
            mse=(r-target[ix]).square().mean()
            mse.backward()
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            sched.step()
            stats.append(torch.stack((mse.detach(),norm)))
            if step in STEPS or step==terminal:
                stat=torch.stack(stats).mean(0).tolist()
                assert np.isfinite(stat).all()
                stats.clear()
                row=score(net,zdev,rapid,s.scale,controls[step])
                p=OUT/'checkpoints'/f'{arm}_{step}.pt'
                write_tensor(p,{k:v.detach().cpu() for k,v in net.state_dict().items()})
                row.update(arm=arm,step=step,path=str(p.relative_to(ROOT)),sha256=sha(p),train_mse=stat[0],grad=stat[1])
                rows.append(row)
                torch.cuda.synchronize()
                elapsed_now=elapsed+perf_counter()-tic
                write_tensor(key,dict(step=step,elapsed=elapsed_now,model=net.state_dict(),optimizer=opt.state_dict(),
                    scheduler=sched.state_dict(),rng=random_state(),rows=rows,input_sha=ident,schedule_sha=schedule_id))
                atomic_json(receipt,dict(updates=step,elapsed=elapsed_now,restore_seconds=restore_seconds,rows=rows,
                          input_sha=ident,schedule_sha=schedule_id,seed=42,physical_scale=s.scale))
                print('STEP',arm,step,row['gain_pct'],row['tracks_won'],flush=True)
        del zz,zdev


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--arms',nargs='+',default=ARMS)
    p.add_argument('--terminal',type=int,choices=STEPS,default=1000)
    a=p.parse_args()
    run(a.arms,a.terminal)
