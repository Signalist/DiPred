"""Matched short branches of a target-consistent, normalized four-structure objective."""
from time import perf_counter
import torch
from research.corrector_consistency.model import COS_FLOOR, MASK_THRESHOLD, neighbors
from research.corrector_boundary_access.model import network
from research.corrector_residual_feedback.model import predict
from research.corrector_residual_feedback.run import references
from research.corrector_spacetime_optimization.fit import restore
from .common import CACHE, OUT, atomic_json, cohort_ids, development, read_json, save_csv, sha, study, subset
from .training import checkpoint, design, metrics

NAMES=('MAG','DIR','VEL','ACC')
GROUPS=dict(MSE=(),Spatial=NAMES[:2],Time=NAMES[2:],Joint=NAMES)


def relations(z):
    m=torch.linalg.vector_norm(z,dim=1,keepdim=True)
    n=z/m.clamp_min(COS_FLOOR)
    for (a,b),(p,q) in zip(neighbors(m),neighbors(n)):
        yield a-b,(p*q).sum(1,keepdim=True).clamp(-1,1),(a>MASK_THRESHOLD)&(b>MASK_THRESHOLD)


def discrepancies(r,y,floors,active):
    out={}
    if set(active)&set(NAMES[:2]):
        mag=angle=count=0
        pairs=0
        for (a,cos,_),(b,truth,ok) in zip(relations(r),relations(y)):
            if 'MAG' in active:
                mag=mag+((a-b).square()/(floors['MAG']+b.square())).sum()
            if 'DIR' in active:
                angle=angle+(((cos-truth).square()/(floors['DIR']+truth.square()))*ok).sum()
                count=count+ok.sum()
            pairs+=a.numel()
        if 'MAG' in active:
            out['MAG']=mag/pairs
        if 'DIR' in active:
            out['DIR']=angle/count.clamp_min(1)
    for n,k in enumerate(NAMES[2:],1):
        if k in active:
            a,b=(v.diff(n=n,dim=2) for v in (r,y))
            out[k]=((a-b).square().sum(1)/(floors[k]+b.square().sum(1))).mean()
    return out


def run():
    assert not (OUT/'FROZEN.json').exists()
    s=study()
    train=s.get('train')[0]
    _,ext=development(s)
    dev=subset(ext,cohort_ids(ext.cases))
    matrix=torch.tensor(read_json(OUT/'transfer.json')['matrix'],device=train.p.device,dtype=torch.double)
    z,zdev=(design(v,s,s.scale,matrix,'Delay') for v in (train,dev))
    y=(train.y-train.p)/s.scale
    statefile=OUT/'training_states'/'Delay_1000.pt'
    if not statefile.exists():
        from shutil import copyfile
        statefile.parent.mkdir(exist_ok=True)
        copyfile(CACHE/'Delay_state.pt',statefile)
    cp=next(r for r in read_json(CACHE/'fit_log.json')['Delay']['rows'] if r['step']==1000)
    state=torch.load(statefile,map_location='cpu',weights_only=False)
    assert cp['step']==state['step']==1000 and cp['sha256']==sha(s.out.parent.parent/cp['path'])
    def restored():
        model=network(references()[2],z.device)
        opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.00001)
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=5999,eta_min=1e-6)
        restore(model,opt,scheduler,state)
        return model,opt,scheduler
    model,_,_=restored()
    ix=s.schedule[1000].to(z.device)
    label=y[ix]
    weights={}
    floor_ids=s.schedule[::375].flatten().unique()
    calibration=y[floor_ids]
    samples=list(relations(calibration))
    floors=dict(MAG=sum(float(a.square().sum()) for a,_,_ in samples)/sum(a.numel() for a,_,_ in samples),
                DIR=sum(float((b.square()*ok).sum()) for _,b,ok in samples)/sum(float(ok.sum()) for _,_,ok in samples),
                VEL=float(calibration.diff(dim=2).square().sum(1).mean()),ACC=float(calibration.diff(n=2,dim=2).square().sum(1).mean()))
    pred=model(z[ix])
    parts={'MSE':(pred-label).square().mean(),**discrepancies(pred,label,floors,NAMES)}
    grads={k:torch.cat([g.flatten() for g in torch.autograd.grad(v,tuple(model.parameters()),retain_graph=True)]) for k,v in parts.items()}
    norms={k:float(g.norm()) for k,g in grads.items()}
    weights={k:.025*norms['MSE']/norms[k] for k in NAMES}
    cosines={k:float((grads[k]@grads['MSE'])/(grads[k].norm()*grads['MSE'].norm())) for k in NAMES}
    truth=label.clone().requires_grad_()
    zero=discrepancies(truth,label,floors,NAMES)
    assert all(float(v)==0 and not torch.count_nonzero(torch.autograd.grad(v,truth,retain_graph=True)[0]) for v in zero.values())
    atomic_json(OUT/'aux_calibration.json',dict(floors=floors,weights=weights,cosine=cosines,grad_norm=norms,
               prefix_weight_sha256=cp['sha256'],prefix_state_sha256=sha(statefile),floor_ids=floor_ids.tolist(),truth_stationary=True))
    rows=[]
    for arm,active in GROUPS.items():
        begin=perf_counter()
        name='Structure-'+arm
        model,opt,scheduler=restored()
        losses=[]
        for step in range(1000,1500):
            ix=s.schedule[step].to(z.device)
            opt.zero_grad(set_to_none=True)
            r=model(z[ix])
            v=discrepancies(r,y[ix],floors,active)
            mse=(r-y[ix]).square().mean()
            loss=mse+sum(weights[k]*v[k] for k in active)
            loss.backward()
            g=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            scheduler.step()
            losses.append(torch.stack([loss.detach(),mse.detach(),g]))
        avg=torch.stack(losses).mean(0).tolist()
        summary,tracks=metrics(dev,predict(model,zdev,s.scale))
        with torch.no_grad():
            test_ids=torch.arange(len(dev.cases),device=z.device)
            structures={k:0. for k in NAMES}
            for part in test_ids.split(8):
                vals=discrepancies(model(zdev[part]),(dev.y[part]-dev.p[part])/s.scale,floors,NAMES)
                for k in NAMES:
                    structures[k]+=float(vals[k])*len(part)/len(test_ids)
        row=dict(arm=name,**checkpoint(name,1500,model),updates=500,elapsed=perf_counter()-begin,
                 train_loss=avg[0],train_mse=avg[1],gradient=avg[2],**summary,tracks=tracks,**structures)
        rows.append(row)
        atomic_json(OUT/'auxiliary.json',dict(rows=rows))
        print('AUX',name,row['mse'],row['elapsed'],flush=True)


if __name__=='__main__':
    run()
