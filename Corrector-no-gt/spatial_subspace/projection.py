"""Train-only projector regression, same-state oracle tests and a deployable remaining-error projection."""
import argparse
import torch
import pandas as pd
from flow import Native,fields
from correct import stage
from .common import OUT,WEIGHTS,Background,batches,issue,load_head
from .patches import K,field,patches,decompose,diagnostics,overlap,spectral


def frame_matrix(z,axis):
    m=patches(z)
    return m if axis=='coordinate' else m.transpose(-1,-2)


def truthspace(target,axis):
    m=target if axis=='coordinate' else target.transpose(-1,-2)
    ev,q=spectral(m)
    q=q[...,-K:]
    if axis=='location':
        q=(m.transpose(-1,-2)@q)/(ev[...,None,-K:]*m.size(-1)).clamp_min(1e-24).sqrt()
    return ev,q


def gram(z,axis):
    m=frame_matrix(z,axis)
    g=m@m.transpose(-1,-2)
    return g/g.diagonal(dim1=-1,dim2=-2).sum(-1)[...,None,None].clamp_min(1e-20)


def signals(i,h,b,c,a,mu,axis='coordinate'):
    # Traces normalized independently, so spatial orientation and energy do not coincide.
    fs=[a,a-c,c,b-b.mean(2,keepdim=True),b-i.mean(2,keepdim=True),
        i[:,:,-1:]-i.mean(2,keepdim=True),mu-i.mean(2,keepdim=True),h[:,:,-1:]-mu]
    return torch.stack([gram(f,axis).expand(-1,20,-1,-1) for f in fs],-1)


def objects(r,c,a):
    return {'raw':(r,a),'centered':(r-r.mean(2,keepdim=True),a-a.mean(2,keepdim=True)),
            'remaining':(r-c,a-c)}


def training(axis='coordinate', *, net=None, target_objects=None, output_path=None):
    net=load_head('A') if net is None else net
    native,bg=Native(),Background()
    stats={}
    for rows,i in batches('train',[20,240],200):
        mu=bg.memory(i,[v['group'] for v in rows])
        y=fields(rows,20,200)
        for policy in [net,lambda x,h,b,t,m,c:c]:
            for t,h,b,c,_ in issue(native,bg,i,mu,200,policy):
                a=net(i,h,b,t,mu,c)
                f=signals(i,h,b,c,a,mu,axis).double()
                flat=f.reshape(-1,f.size(-1))
                for obj,(r,_) in objects(y[:,:,t:t+20]-b,c,a).items():
                    if target_objects is not None and obj not in target_objects:
                        continue
                    ev,q=truthspace(frame_matrix(r,axis),axis)
                    target=(q@q.transpose(-1,-2)).double()
                    valid=diagnostics(ev,K)[0]
                    fm=f*valid[...,None,None,None]
                    ym=target*valid[...,None,None]
                    terms=[valid.double().sum(0),fm.sum(0),ym.sum(0),flat.T@fm.reshape_as(flat),
                           flat.T@ym.reshape(-1,1)]
                    key=(stage(t),obj)
                    if key not in stats:stats[key]=terms
                    else:
                        for old,new in zip(stats[key],terms):old+=new
    fitted={}
    for key,(n,sx,sy,xx,xy) in stats.items():
        assert n.min()>0
        meanx=sx/n[:,None,None,None]
        meany=sy/n[:,None,None]
        k=sx.size(-1)
        xx-=meanx.reshape(-1,k).T@sx.reshape(-1,k)
        xy-=meanx.reshape(-1,k).T@sy.reshape(-1,1)
        ridge=xx.diagonal().mean()*.005
        w=torch.linalg.solve(xx+ridge*torch.eye(k,device=xx.device),xy).flatten()
        fitted[key]=dict(w=w.float().cpu(),bias=(meany-meanx@w).float().cpu(),prior=meany.float().cpu(),n=n.cpu())
    torch.save(fitted,output_path or fitfile(axis))


def fitfile(axis):
    return WEIGHTS/('projector_regression.pt' if axis=='coordinate' else 'projector_location.pt')


class Estimated:
    def __init__(self,axis='coordinate'):
        self.axis=axis
        self.fit={key:{k:z.cuda() for k,z in v.items()} for key,v in torch.load(fitfile(axis)).items()}

    def subspace(self,f,t,obj,which):
        model=self.fit[stage(t),obj]
        stat=f@model['w']+model['bias'] if which!='prior' else model['prior'].expand_as(f[...,0])
        if which=='pooled':
            stat=stat.mean(1,keepdim=True).expand_as(stat)
        _,v=decompose(stat)
        return v[...,-K:]

    def correct(self,i,h,b,t,mu,c,a,obj,which):
        q=self.subspace(signals(i,h,b,c,a,mu,self.axis),t,obj,which)
        delta=frame_matrix(a if obj=='raw' else a-c,self.axis)
        p=q@(q.transpose(-1,-2)@delta)
        return (0 if obj=='raw' else c)+field(p if self.axis=='coordinate' else p.transpose(-1,-2))


def evaluate(axis='coordinate'):
    native,bg,net,est=Native(),Background(),load_head('A'),Estimated(axis)
    out=[]
    for rows,i in batches('development',[400,40],400):
        mu=bg.memory(i)
        for label,policy in [('A',net),('analogsplit',lambda x,h,b,t,m,c:c)]:
            path=list(issue(native,bg,i,mu,400,policy))
            y=fields(rows,20,400)
            for t,h,b,c,_ in path:
                if axis=='location' and t not in (0,20,80,180,380):
                    continue
                a=net(i,h,b,t,mu,c)
                f=signals(i,h,b,c,a,mu,axis)
                for obj,(r,proposal) in objects(y[:,:,t:t+20]-b,c,a).items():
                    target,p=frame_matrix(r,axis),frame_matrix(proposal,axis)
                    ev,q=truthspace(target,axis)
                    valid=diagnostics(ev,K)[0]
                    if not valid.all(): raise ValueError('Unidentifiable offline truth basis; score valid frames explicitly.')
                    rng=torch.Generator().manual_seed(714)
                    ix=torch.randperm(20,generator=rng).to(q.device)
                    spaces={'oracle':q,'oracle_lag1':q.roll(1,1),'oracle_lag10':q.roll(10,1),
                            'oracle_shuffle':q[:,ix]}
                    spaces.update({name:est.subspace(f,t,obj,name) for name in ['prior','estimated','pooled']})
                    for name,u in [('unprojected',None)]+list(spaces.items()):
                        selected=p if u is None else u@(u.transpose(-1,-2)@p)
                        weight=selected.square().sum((-1,-2),keepdim=True).sqrt()/p.square().sum((-1,-2),keepdim=True).sqrt().clamp_min(1e-20)
                        matched=weight*p
                        # Same leads for all comparisons; lag1 has no predecessor for lead 1.
                        align=torch.ones_like(valid,dtype=p.dtype) if u is None else overlap(q,u)
                        captured=target.square().mean((-1,-2)) if u is None else (u.transpose(-1,-2)@target).square().sum((-1,-2))/(target.size(-1)*target.size(-2))
                        tf=target.square().mean((-1,-2))
                        err=(selected-target).square().mean((-1,-2))
                        diff=field(selected-target if axis=='coordinate' else (selected-target).transpose(-1,-2))
                        meanerr=diff.mean(2,keepdim=True).square().flatten(1).mean(1)
                        delta=diff-diff.mean(2,keepdim=True)
                        metrics=dict(mse=err.mean(1),mse_leads2to20=err[:,1:].mean(1),
                             equal_energy_shrink_mse=(matched-target).square().mean((1,2,3)),
                             mean_error=meanerr,fluct_error=delta.square().mean((1,2,3,4)),
                             overlap=align.mean(1),overlap2to20=align[:,1:].mean(1),
                             truth_capture=captured.mean(1)/tf.mean(1),energy=selected.square().mean((1,2,3)))
                        matrix=torch.stack(list(metrics.values()),1).cpu().numpy()
                        for j,row in enumerate(rows):
                            out.append(dict(file=row['file'],start=row['start'],group=row['group'],first=t+1,
                                trajectory=label,object=obj,method=name,**dict(zip(metrics,matrix[j]))))
    pd.DataFrame(out).to_csv(OUT/('offline_projection.csv' if axis=='coordinate' else 'offline_location.csv'),index=False)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--axis',choices=['coordinate','location'],default='coordinate')
    args=p.parse_args()
    with torch.no_grad():
        training(args.axis)
        evaluate(args.axis)
