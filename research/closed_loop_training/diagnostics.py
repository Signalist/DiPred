"""Offline paired-reference error geometry and finite-horizon physical state perturbations."""
import json
import numpy as np
import pandas as pd
import torch
from .core import Endpoints, OUT, PILOT, cases, network, sha, step
from .train import source

def load(name):
    spec=json.loads((OUT/(name+'.json')).read_text())
    path=OUT/(name+'.pt')
    assert spec['weight_sha']==sha(path)
    m=network(spec['kind'],spec['seed'],spec['no_action'],spec['spatial'])
    m.load_state_dict(torch.load(path))
    return m.eval().requires_grad_(False),spec

def descriptors(h,r):
    def rms(v):return v.square().mean((2,3,4)).sqrt()
    return torch.cat([h.mean((2,3,4)),rms(h-h.mean(2,keepdim=True)),rms(h[:,:,1:]-h[:,:,:-1]),
                      rms(h[:,:,:,:,1:]-h[:,:,:,:,:-1]),rms(r)],1).double()

def avg(a):return a.double().flatten(1).mean(1)
def rms(a):return avg(a.double().square()).sqrt()
def geometry(y,field_truth,field_own):
    intrinsic=(y-field_truth).double()
    propagated=(field_truth-field_own).double()
    return [avg(intrinsic.square()),avg(propagated.square()),2*avg(intrinsic*propagated),
            avg((y.double()-field_own.double()).square())]

@torch.no_grad()
def run():
    ep=Endpoints()
    seq,tape,_=source('A','corr',PILOT,ep)
    stats=[]
    for j in range(9):
        if j:
            b,h=tape[:,j-1].unbind(1);r=h-b
        else:
            h=seq[:,:,:20];r=torch.zeros_like(h)
        v=descriptors(h,r)
        # Regularized covariance within each age, source only, at file level.
        mean=v.mean(0);dev=v.std(0).clamp_min(1.e-5)
        z=(v-mean)/dev
        cov=z.T@z/(len(z)-1)+.2*torch.eye(z.shape[1])
        stats.append((mean.cuda(),dev.cuda(),torch.linalg.inv(cov).cuda()))
    records=[];pulses=[]
    for role in ('fit','selection'):
        uv,rows=cases(role)
        if role=='fit':
            uv=uv[PILOT];rows=[rows[k] for k in PILOT]
        for kind in ('inverse','direct'):
            for regime in ('offline','stop','full'):
                name=f'A-corr-{kind}-{regime}-s42-n48-h2'
                m,_=load(name)
                for i in range(0,len(uv),4):
                    seq=uv[i:i+4].cuda()
                    x=h=seq[:,:,:20].contiguous()
                    r=torch.zeros_like(x)
                    h_ref=x
                    for j in range(9):
                        htrue=seq[:,:,20*j:20*j+20]
                        y=seq[:,:,20*j+20:20*j+40]
                        p,b,s=step(ep,m,'corr',x,h,r,j)
                        bt,st=ep.fields('corr',x,htrue,j)
                        _,next_ref=ep.fields('corr',x,h_ref,j)
                        # Initial observed field and clock are identical on both
                        # oracle/history queries. CORR has no further hidden memory.
                        mu,sd,inv=stats[j]
                        z=(descriptors(h,r)-mu)/sd
                        shift=(z*(z@inv)).sum(1).clamp_min(0).sqrt()
                        e=(y-s).double();d=(p-s).double()
                        alt,gain,op=m.field(h,r,b,s,j,details=True)
                        zero=m.field(h,r,b,s,j,ablate=True)
                        vals=geometry(y,bt,b)+geometry(y,st,s)+[rms(h-htrue),rms(h-h_ref),shift,
                            rms(r),rms(d),2*avg(e*d),avg(d.square()),avg(e.square()-(y-p).double().square()),
                            avg((y-zero).double().square())-avg((y-p).double().square()),
                            gain.reshape(len(h),-1).mean(1),op.reshape(len(h),-1).mean(1)]
                        keys=['b_defect','b_feedback','b_cross','b_total','s_defect','s_feedback','s_cross','s_total',
                              'history_truth_rms','history_ref_rms','fit_mahalanobis','action_rms','delta_rms',
                              'twice_inner','delta_energy','real_gain','gain_over_zero_test','field_fro','operator_sample']
                        for row,values in zip(rows[i:i+len(h)],torch.stack(vals,1).cpu().tolist()):
                            records.append(dict(role=role,arm=name,file=row['file'],start=row['start'],block=j+1,**dict(zip(keys,values))))
                        if role=='selection' and kind=='direct' and regime=='full' and j in (1,5):
                            pulses.extend(perturb(ep,m,x,h,r,seq,j,rows[i:i+len(h)]))
                        h,r,h_ref=p,p-b,next_ref
    df=pd.DataFrame(records)
    for ref in ('b','s'):
        assert np.allclose(df[ref+'_total'],sum(df[ref+'_'+k] for k in ('defect','feedback','cross')),atol=2e-10,rtol=1e-6)
    assert np.allclose(df.twice_inner-df.delta_energy,df.real_gain,rtol=1e-6,atol=2e-10)
    df.to_csv(OUT/'decomposition.csv.gz',index=False)
    pd.DataFrame(pulses).to_csv(OUT/'pulses.csv.gz',index=False)

def perturb(ep,m,x,h,r,seq,j,rows):
    result=[]
    gen=torch.Generator(device=h.device).manual_seed(3841+j)
    noise=torch.randn(h.shape,device=h.device,generator=gen)
    for kind in ('published','action','initial_memory'):
        for eps in (1e-5,1e-4):
            dx=noise*eps if kind=='initial_memory' else torch.zeros_like(noise)
            dh=noise*eps if kind=='published' else torch.zeros_like(noise)
            dr=noise*eps if kind in ('published','action') else torch.zeros_like(noise)
            x1,x2=x+dx,x-dx
            h1,h2=h+dh,h-dh
            r1,r2=r+dr,r-dr
            scale=(rms(x1-x2).square()+rms(h1-h2).square()+rms(r1-r2).square()).sqrt()
            for k in range(j,9):
                p1,b1,_=step(ep,m,'corr',x1,h1,r1,k)
                p2,b2,_=step(ep,m,'corr',x2,h2,r2,k)
                h1,r1=p1,p1-b1
                h2,r2=p2,p2-b2
                dg=rms(h1-h2)/scale
                total=(rms(x1-x2).square()+rms(h1-h2).square()+rms(r1-r2).square()).sqrt()/scale
                for row,a,b in zip(rows,dg.tolist(),total.tolist()):
                    result.append(dict(file=row['file'],start=row['start'],first_block=j+1,lead=k-j+1,
                        direction=kind,epsilon=eps,published_gain=a,state_gain=b))
    return result

if __name__=='__main__':run()
