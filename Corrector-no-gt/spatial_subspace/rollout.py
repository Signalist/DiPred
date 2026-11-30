"""Score autonomous issued forecasts before exposing any held-out target to the scoring code."""
import argparse
import time
import torch
import pandas as pd
from flow import Native,fields
from .common import OUT,Background,batches,issue,load_head
from .projection import Estimated


def make_policy(name,seed,bg):
    net=None if name in ['native','analogsplit','analogdiagonal'] else load_head(name[0] if name[0] in 'ABCDE' else 'A',seed)
    projected=name.startswith(('project_', 'location_'))
    axis='location' if name.startswith('location_') else 'coordinate'
    est=Estimated(axis) if projected else None
    def policy(x,h,b,t,m,c):
        if name=='native':return torch.zeros_like(b)
        if name=='analogsplit':return c
        if name=='analogdiagonal':return bg.correction(x,h,b,t,m,True)
        a=net(x,h,b,t,m,c)
        if projected:
            _,obj,which=name.split('_')
            scale_controls={'shrink':'estimated', 'shrinkprior':'prior', 'shrinkpooled':'pooled'}
            candidate=est.correct(x,h,b,t,m,c,a,obj,scale_controls.get(which,which))
            if which in scale_controls:
                anchor=c if obj=='remaining' else 0.
                norm=lambda z:z.square().mean((1,3,4),keepdim=True).sqrt()
                a=anchor+(a-anchor)*norm(candidate-anchor)/norm(a-anchor).clamp_min(1e-12)
            else:
                a=candidate
        if name.endswith('_lock'):
            a=c.mean(2,keepdim=True)+(a-a.mean(2,keepdim=True))
        return a
    return policy


def evaluate(name,seed,native,bg):
    policy=make_policy(name,seed,bg)
    byframe=[]
    bywindow=[]
    elapsed=0
    for rows,x in batches('development',[400,40],400):
        torch.cuda.synchronize()
        tic=time.perf_counter()
        mu=bg.memory(x)
        released=[(b+c,c,base) for t,h,b,base,c in issue(native,bg,x,mu,400,policy)]
        torch.cuda.synchronize()
        elapsed+=time.perf_counter()-tic
        y=fields(rows,20,400)
        for j,(p,c,base_c) in enumerate(released):
            t=j*20
            target=y[:,:,t:t+20]
            err=p-target
            sq=lambda z:z.square().flatten(1).mean(1)
            pp=p-p.mean(2,keepdim=True)
            yy=target-target.mean(2,keepdim=True)
            pe,te=sq(pp),sq(yy)
            cov=(pp*yy).flatten(1).mean(1)
            vals=dict(mse=sq(err),mean_error=sq(err.mean(2,keepdim=True)),fluct_error=sq(pp-yy),
                pred_fluct=pe,truth_fluct=te,phase=cov/(pe*te).sqrt().clamp_min(1e-20),
                c_energy=sq(c),delta_mean=sq((c-base_c).mean(2,keepdim=True)),delta_energy=sq(c-base_c))
            w=torch.stack(list(vals.values()),1).cpu().numpy()
            frame=err.square().mean((-1,-2)).cpu().numpy()
            for i,row in enumerate(rows):
                key=dict(file=row['file'],group=row['group'],start=row['start'],name=name,seed=seed)
                bywindow.append(dict(key,first=t+1,**dict(zip(vals,w[i]))))
                for lead in range(20):
                    byframe.append(dict(key,lead=t+lead+1,u_mse=frame[i,0,lead],v_mse=frame[i,1,lead],
                                        mse=frame[i,:,lead].mean()))
    win=pd.DataFrame(bywindow)
    win.to_csv(OUT/f'windows_{name}_{seed}.csv',index=False)
    pd.DataFrame(byframe).to_csv(OUT/f'frames_{name}_{seed}.csv',index=False)
    print(name,seed,win[win['first']<=200].mse.mean(),win[win['first']>360].mse.mean(),elapsed,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--names',nargs='+',required=True)
    p.add_argument('--seeds',type=int,nargs='+',default=[42])
    args=p.parse_args()
    with torch.no_grad():
        native,bg=Native(),Background()
        for seed in args.seeds:
            for name in args.names:evaluate(name,seed,native,bg)
