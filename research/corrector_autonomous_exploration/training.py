"""Matched-budget MSE fits, signed snapshot reuse and causal screening."""
import argparse
from time import perf_counter

import numpy as np
import torch
from research.corrector_boundary_access.model import network
from research.corrector_cross_window_spacetime.weights import load_archived
from research.corrector_residual_feedback.data import write_tensor
from research.corrector_residual_feedback.fit import seed
from research.corrector_residual_feedback.model import predict
from research.corrector_residual_feedback.run import references, rms
from research.corrector_residual_optimization.fit import shared_plan
from research.corrector_spacetime_optimization.fit import random_state, restore
from research.corrector_window_study.data import tensor_sha
from .common import (CACHE, OUT, PRIOR, ROOT, atomic_json, cohort_ids, development, groups,
                     read_json, register, save_csv, sha, study, subset)
from .features import fit_transfer, inputs


def design(data, subject, scale, matrix, arm, history=None):
    h = data.x.double()-data.previous_p.double() if history is None else history
    return torch.cat([inputs(x,p,t,subject.norm,scale,matrix,arm)
                      for x,p,t in zip(data.x.split(12),data.p.split(12),h.split(12))])


@torch.inference_mode()
def metrics(data, delta):
    by_lead = (data.p.double()+delta.double()-data.y.double()).square().mean((1,3,4)).cpu().numpy()
    tracks = {f:by_lead[ix].mean(0) for f,ix in groups(data.cases).items()}
    all_lead = np.stack(list(tracks.values())).mean(0)
    out=dict(mse=float(all_lead.mean()),first_two=float(all_lead[:2].mean()))
    for block in ('early','middle','late'):
        ix = [i for i,c in enumerate(data.cases) if c.get('block')==block]
        if ix:
            tracks_b=groups([data.cases[i] for i in ix])
            out[block]=float(np.mean([by_lead[np.array(ix)[j]].mean() for j in tracks_b.values()]))
    return out,{f:float(v.mean()) for f,v in tracks.items()}


def archive(arm, step):
    model=read_json(PRIOR/'fits_main.json')['models'][arm]
    row=next(r for r in model['training'] if r['step']==step)
    assert sha(ROOT/row['path'])==row['sha256']==read_json(PRIOR/'artifact_audit.json')['checkpoints'][row['path']]
    return row


def checkpoint(arm, step, model):
    path=OUT/'checkpoints'/f'{arm}_{step}.pt'
    write_tensor(path,{k:v.detach().cpu() for k,v in model.state_dict().items()})
    return dict(step=step,path=str(path.relative_to(ROOT)),sha256=sha(path))


def run(arms, terminal, scope='main'):
    assert not (OUT/'FROZEN.json').exists()
    register()
    tick=perf_counter()
    subject=study()
    train=subject.get('train')[0]
    scale=subject.scale
    schedule=subject.schedule
    if scope=='main':
        matrix=torch.tensor(read_json(OUT/'transfer.json')['matrix'],dtype=torch.double,device=train.p.device)
        _,extended=development(subject)
        dev=subset(extended,cohort_ids(extended.cases))
        del extended
    else:
        plan=read_json(ROOT/'results/corrector_spacetime_validation/outer_split_manifest.json')[scope]
        train=subset(train,plan['active'])
        assert not set(groups(train.cases))&set(plan['held_files'])
        scale=rms(train)
        schedule=shared_plan(train)
        matrix=fit_transfer(train,list(range(len(train.cases))))
        atomic_json(OUT/f'transfer_{scope}.json',dict(matrix=matrix.cpu().tolist(),scale=scale,tracks=sorted(groups(train.cases)),excluded=plan['held_files']))
        dev=None
    data_seconds=perf_counter()-tick
    init=references()[2]
    schedule=schedule.to(train.p.device)
    signature=tensor_sha(schedule)
    target=(train.y-train.p)/scale
    recorded=read_json(CACHE/'fit_log.json') if (CACHE/'fit_log.json').exists() else {}
    controls={}
    if dev:
        for step in (250,500,1000,1500,2000,4000,6000):
            for arm,geom in [('R-local_MSE','Local'),('R-endpoint_MSE','Endpoint')]:
                row=archive(arm,step)
                if geom=='Local':
                    z=design(dev,subject,scale,matrix,'Local')
                else:
                    from research.corrector_boundary_access.model import design as endpoint
                    z=endpoint(dev.x,dev.p,subject.norm,scale,'R-endpoint',dev.x.double()-dev.previous_p.double())
                summary,tracks=metrics(dev,predict(load_archived(row,z.device),z,scale))
                controls[f'{arm}_{step}']=dict(arm=arm,step=step,reused=True,**summary,tracks=tracks)
        atomic_json(CACHE/'controls.json',controls)
    for arm in arms:
        key=arm if scope=='main' else f'{scope}_{arm}'
        statefile=CACHE/f'{key}_state.pt'
        z=design(train,subject,scale,matrix,arm)
        if dev:
            zdev=design(dev,subject,scale,matrix,arm)
        seed()
        model=network(init,z.device)
        opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.00001)
        lr=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=5999,eta_min=1e-6)
        start=0
        rows=[]
        elapsed=0.
        if statefile.exists():
            state=torch.load(statefile,map_location='cpu',weights_only=False)
            assert state['schedule_sha256']==signature and state['arm']==key
            restore(model,opt,lr,state)
            start,rows,elapsed=state['step'],state['rows'],state['elapsed']
        assert start<=terminal
        stat=[]
        begin=perf_counter()
        for i in range(start+1,terminal+1):
            batch=schedule[i-1]
            opt.zero_grad(set_to_none=True)
            output=model(z[batch])
            loss=(output-target[batch]).square().mean()
            loss.backward()
            grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            lr.step()
            stat.append(torch.stack((loss.detach(),grad)))
            if i in (250,500,1000,1500,2000,4000,6000) or i==terminal:
                v=torch.stack(stat).mean(0).tolist()
                assert np.isfinite(v).all()
                stat.clear()
                row=dict(arm=key,scope=scope,**checkpoint(key,i,model),train_loss=v[0],gradient_norm=v[1],reused=False)
                if dev:
                    summary,tracks=metrics(dev,predict(model,zdev,scale))
                    ctl=controls[f'R-local_MSE_{i}']
                    row.update(**summary,tracks=tracks,vs_local=100*(1-summary['mse']/ctl['mse']),
                               better_tracks=sum(tracks[f]<ctl['tracks'][f] for f in tracks))
                torch.cuda.synchronize()
                row['elapsed']=elapsed+perf_counter()-begin
                rows.append(row)
                write_tensor(statefile,dict(step=i,arm=key,rows=rows,elapsed=row['elapsed'],model=model.state_dict(),
                           optimizer=opt.state_dict(),scheduler=lr.state_dict(),rng=random_state(),schedule_sha256=signature))
                recorded[key]=dict(rows=rows,updates=i,data_restore_seconds=data_seconds,scale=scale,schedule_sha256=signature)
                atomic_json(CACHE/'fit_log.json',recorded)
                print('STEP',key,i,row.get('vs_local'),row.get('better_tracks'),row['elapsed'],flush=True)
        del z


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--arms',nargs='+',required=True)
    p.add_argument('--terminal',type=int,required=True)
    p.add_argument('--scope',default='main')
    a=p.parse_args()
    run(a.arms,a.terminal,a.scope)
