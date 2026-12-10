"""Real-window fit with predeclared source Q1–3 selection. No outer labels here."""
import argparse
import csv
import json
import time
import numpy as np
import torch
from coupled_model import CoupledGenerator, MixedPrior, ROOT, monotone
from fit_transport import prepare
from fit_state import device, probability
from queries import ROOT as OLD, query
from scoring import empirical_crps


def tiny(arm,prior,tr):
    z,s,target,_ = tr
    z,s,target = [v[[0,-1]] for v in (z,s,target)]
    torch.manual_seed(345)
    net=CoupledGenerator(arm).cuda()
    opt=torch.optim.Adam(net.parameters(),lr=.001)
    noise=prior.sample(s,2,torch.Generator(device='cuda').manual_seed(77))
    delta=(net.sample(z,s,noise)-noise).abs().amax().item()
    assert delta<1e-6
    history=[]
    for i in range(51):
        loss=net.nll(z,s,target,prior).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        history.append([i,loss.item(),net.encoder[0].weight.grad.norm().item(),net.condition.weight.grad.norm().item()])
        if i<50:
            torch.nn.utils.clip_grad_norm_(net.parameters(),2)
            opt.step()
    assert history[1][2]>0 and history[1][3]>0 and history[-1][1]<history[0][1]
    with torch.no_grad():
        ctx=net.context(z,s)
        f,lj=net.apply_transform(target,ctx,False)
        x,j=net.apply_transform(f,ctx,True)
        err=(x-target).abs().amax().item()
        assert err<.001 and (lj-j).abs().amax().item()<1e-5
        x=torch.linspace(-2,2,17,dtype=torch.float64).reshape(1,1,17,1,1)
        p=torch.randn(1,1,4,17,1,1,dtype=torch.float64)
        forward,log=monotone(x+.0123,p,False)
        dy=(monotone(x+.012301,p,False)[0]-monotone(x+.012299,p,False)[0])/.000002
        jac=(log.exp()-dy).abs().amax().item()
        assert jac<1e-7
    (ROOT/f'coupled_{arm}_e0.json').write_text(json.dumps(dict(identity_physical=delta,inverse_standardized=err,
        scalar_jacobian_max=jac,columns=['step','nll','encoder_grad','detail_coupling_grad'],tiny=history),indent=2))


@torch.no_grad()
def validate(net,prior,val,unit):
    z,s,target,rows=val
    weights=torch.tensor(probability(rows),device='cuda',dtype=torch.float32)
    scores=[]
    likelihood=[]
    for j in range(0,len(z),2):
        ix=slice(j,j+2)
        # Fixed 32-member batch/seed, independent of the final common evaluation panel.
        rng=torch.Generator(device='cuda').manual_seed(62188+j)
        ez=prior.sample(s[ix],32,rng)
        d=net.sample(z[ix],s[ix],ez)
        t=query(s[ix]*target[ix])[:,:3]
        q=query(d)[...,:3]
        scores.append(empirical_crps(q,t)/unit[:3])
        likelihood.append(net.nll(z[ix],s[ix],target[ix],prior))
    q=weights@torch.cat(scores)
    return q.tolist(), (weights@torch.cat(likelihood)).item()


def train(arm,seed,steps,prior,tr,val,unit):
    torch.manual_seed(seed)
    net=CoupledGenerator(arm).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0006,weight_decay=.0001)
    z,s,target,rows=tr
    aligned_budget=arm.endswith('matched')
    batch=4 if aligned_budget else 8
    interval=200 if aligned_budget else 300
    order=np.random.default_rng(seed).choice(len(z),(steps,batch),p=probability(rows))
    best=float('inf')
    key=f'coupled_{arm}_{seed}'
    clock=time.perf_counter()
    with (ROOT/f'{key}_training.csv').open('w',newline='') as out:
        writer=csv.writer(out)
        writer.writerow(['step','seconds','lr','train_nll','gradient','encoder_gradient','coupling_gradient',
                         'source_Q1','source_Q2','source_Q3','source_nll'])
        for i in range(steps+1):
            lr=(.0004 if i<1200 else .0001) if aligned_budget else (.0006 if i<1800 else .00015)
            valrow=['']*4
            if i%interval==0 or i==steps:
                q,nll=validate(net,prior,val,unit)
                score=float(np.mean(q))
                valrow=[*q,nll]
                if score < best:
                    best=score
                    torch.save(dict(arm=arm,seed=seed,step=i,source_q123=score,weights=net.state_dict()), ROOT/f'{key}_best.pt')
                print(key,i,'q123',round(score,6),'nll',round(nll,6),'seconds',round(time.perf_counter()-clock,1),flush=True)
            trainrow=['']*4
            if i<steps:
                ix=order[i]
                opt.param_groups[0]['lr']=lr
                loss=net.nll(z[ix],s[ix],target[ix],prior).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                grad=torch.nn.utils.clip_grad_norm_(net.parameters(),2)
                trainrow=[loss.item(),grad.item(),net.encoder[0].weight.grad.norm().item(),net.condition.weight.grad.norm().item()]
                if not np.isfinite(trainrow).all(): raise ValueError(trainrow)
                opt.step()
            writer.writerow([i,time.perf_counter()-clock,lr,*trainrow,*valrow])
            if i%interval==0:out.flush()
    torch.save(dict(arm=arm,seed=seed,step=steps,weights=net.state_dict()), ROOT/f'{key}_last.pt')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--arms',nargs='+',default=['haar','pixels'])
    p.add_argument('--seeds',nargs='+',type=int,default=[42])
    p.add_argument('--steps',type=int,default=3600)
    p.add_argument('--e0',action='store_true')
    a=p.parse_args()
    device()
    prior=MixedPrior()
    unit=torch.load(OLD/'audit_scalar.pt',map_location='cuda')['query_unit']
    tr,val=prepare('fit',prior.law),prepare('source_selection',prior.law)
    for arm in a.arms:
        if a.e0:tiny(arm,prior,tr)
        for seed in a.seeds:train(arm,seed,a.steps,prior,tr,val,unit)
