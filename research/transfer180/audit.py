"""Replay development receipts and check the actual four-denoiser input Jacobian."""
import numpy as np
import pandas as pd
import torch
from research.protocol180.eval_protocol import audit as previous
from research.protocol180.paths import CACHE as OLD_CACHE
from research.protocol180.models import Regression
from research.protocol180.session import Session
from .common import *

def weights(native):
    return sha(b''.join(host(x).tobytes() for x in native.state_dict().values()))

def prefixes():
    reg = Regression('B',{'prefix':True})
    h = torch.zeros(2,2,20,32,64,device='cuda')
    for length in range(9):
        pieces=[]
        for k in range(length):
            for source in range(2):
                v=torch.arange(20,device=h.device)[None,None,:,None,None]+100*k+30*source
                pieces.append((h+v+torch.arange(2,device=h.device)[None,:,None,None,None]*1000
                               +torch.arange(2,device=h.device)[:,None,None,None,None]*3000))
        last=pieces[-1] if length else torch.zeros_like(h)
        state=torch.cat([last]+pieces,dim=2)
        x=reg.features(h,h,h,state,length).reshape(2,32,64,-1)
        expect=h.new_zeros(2,2,2,4)
        if length:
            trace=state[:,:,20:].reshape(2,2,length,2,20,32,64)
            for k in range(length):
                for source in range(2):
                    assert torch.equal(trace[:,:,k,source],pieces[2*k+source])
            for source in range(2):
                expect[:,:,source]=torch.stack(pieces[source::2]).mean(0)[:,:,:,0,0].reshape(2,2,4,5).mean(-1)
        torch.testing.assert_close(x[:,0,0,120:136]*.02,expect.flatten(1))
        torch.testing.assert_close(x[:,0,0,80:120]*.02,last[:,:,:,0,0].flatten(1))

def replay(task,arm,baseline):
    stage='inner' if baseline else 'dev'
    folder=OLD_CACHE/'baselines'/task/arm/'42'/stage if baseline else PARENT/'results/attempts'/task/arm/'42'
    rc=pd.read_csv(folder/'receipts.csv.gz')
    row=episodes(stage)[0];obs=Observations(row);dt=row['dt'];t0=row['issue_time']-19*dt
    model=parent_model(task,arm,42);native=Native()
    session=Session(task,native,model,parent_route(task,arm));session.reset(obs.h,dt,t0)
    for k in range(9):
        q=rc.iloc[k];assert sha(host(session.h).tobytes())==q.h
        b,z=session.predict_block()
        assert b.shape==z.shape==(1,2,20,32,64)
        assert sha(host(b).tobytes())==q.b and sha(host(z).tobytes())==q.z
        if task=='B':session.reveal(obs.label(k),last_frame=40+20*k,observed_through=t0+(39+20*k)*dt)
    return dict(task=task,arm=arm,file=row['file'],seed=42,blocks=native.calls)

def run():
    setup(42);prefixes()
    contract=[]
    keep=previous.save
    try:
        previous.save=lambda p,v:contract.append(v)
        previous.run()
    finally:previous.save=keep
    replayed=[replay(t,a,b) for t,a,b in [('A','A2-spectral',False),('A','A3-closed',False),
              ('B','patch',True),('B','B3-spatial-online',False),('A','simple_open',True),('B','simple_online',True)]]
    nat=Native();before=weights(nat);obs=Observations(episodes('train')[0])
    first=nat(obs.h)
    h=obs.h.detach().requires_grad_(True)
    assert torch.equal(differentiable(nat,h),first)
    correction=(.003*torch.randn_like(first)).requires_grad_(True)
    target=obs.label(1)
    def loss(c):
        return (differentiable(nat,first+c)-target).square().mean()
    g,=torch.autograd.grad(loss(correction),correction)
    direction=(g/g.square().mean().sqrt()).detach()
    tangent=(g*direction).sum().item()
    errors=[]
    with torch.no_grad():
        for eps in (2e-5,1e-5,5e-6):
            fd=((loss(correction+eps*direction)-loss(correction-eps*direction))/(2*eps)).item()
            errors.append(dict(eps=eps,finite_difference=fd,relative=abs(fd-tangent)/abs(tangent)))
    assert abs(tangent)>1e-6 and min(v['relative'] for v in errors)<.015
    assert before==weights(nat) and all(p.grad is None and not p.requires_grad for p in nat.parameters())
    save(RESULTS/'audit.json',dict(parent=git('rev-parse','HEAD'),clock=contract[0],replays=replayed,
         prefix_lengths=list(range(9)),prefix_order='batch,channel,window,B/R,lead,y,x',native=nat.provenance(),
         parameter_buffer_hash=before,forward_bit_exact=True,autograd=tangent,finite_differences=errors,
         data_registry=digest(PARENT/'eval_protocol/episodes.json'),parent_deployments=digest(PLOCK)))
if __name__=='__main__':run()
