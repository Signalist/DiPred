"""Detached on-policy supervised fitting. No gradient traverses Native or future blocks."""
import copy
import time
import numpy as np
import torch
from research.structured_residual.core import Native
from .eval_protocol.engine import episodes,Observations,setup
from .session import Session
from .models import Conv,Regression,Zero,matrix
from .paths import *

SEEDS=(42,7,109)
DOMAINS=('historical','cylinder','controlled_cylinder')

@torch.no_grad()
def sample(task,stage,net,native,writeback):
    """Non-overlapping episodes; release labels only in reveal or after autonomous rollout."""
    bank=[];s=Session(task,native,net,writeback)
    for row in episodes(stage):
        obs=Observations(row);start=row['issue_time']-19*row['dt']
        s.reset(obs.h,row['dt'],start)
        pending=[]
        for k in range(9):
            h,anchor,st=s.h,s.anchor,s.state;b,z=s.predict_block()
            pending.append((h,b,anchor,st,k,z))
            if task=='B':
                y=obs.label(k)
                s.reveal(y,last_frame=40+20*k,observed_through=start+(39+20*k)*row['dt'])
        for h,b,anchor,st,k,z in pending:
            y=obs.label(k)
            bank.append((h,b,anchor,st,k,z,y,row['domain']))
    return bank

def domain_errors(bank):
    return {d:float(torch.stack([(v[5]-v[6]).square().mean() for v in bank if v[-1]==d]).mean()) for d in DOMAINS}

def bank_loss(bank,denom):
    errors=domain_errors(bank)
    return np.mean([errors[d]/denom[d] for d in DOMAINS])

def config(name,wb=True,**kw):
    return dict(name=name,writeback=wb,**kw)

def make(task,cfg,seed):
    kind=cfg['name']
    if kind=='native':return Zero()
    if kind in ('simple','patch'):return Conv(seed,kind,cfg.get('lr_online',0))
    if cfg.get('custom'):
        from importlib import import_module
        decoder=import_module(f'research.protocol180.candidates.{task}.model').Decoder
        return decoder(task,cfg)
    return Regression(task,cfg)

def tensors(model):
    if isinstance(model,Conv):return {'state':{k:v.detach().cpu().clone() for k,v in model.net.state_dict().items()}}
    if isinstance(model,Regression):return {k:getattr(model,k).detach().cpu().clone() for k in ['weights','gram']}
    return {}

def restore(task,cfg,seed,checkpoint):
    model=make(task,cfg,seed)
    if isinstance(model,Zero) and not isinstance(model,(Conv,Regression)):return model
    data=torch.load(checkpoint,map_location='cuda')
    if isinstance(model,Conv):
        model.net.load_state_dict(data['state']);model.seal()
    else:model.weights=data['weights'];model.gram=data['gram']
    model.reset()
    return model

def fit(task,cfg,seed,folder,normalizers):
    setup(seed);gen=np.random.default_rng(seed)
    tic=time.perf_counter();native=Native();model=make(task,cfg,seed)
    folder.mkdir(parents=True,exist_ok=True);path=folder/'model.pt'
    if isinstance(model,Conv):model.seal()
    curve=[];best=float('inf');updates=0;exposures=0;rounds=3 if task=='A' and cfg['writeback'] else 1
    if isinstance(model,Conv):
        opt=torch.optim.AdamW(model.net.parameters(),lr=.0004 if cfg['name']=='simple' else .00015)
    ntrain=9*len(episodes('train'))
    def check(round_id,epoch):
        nonlocal best
        metric=bank_loss(sample(task,'inner',model,native,cfg['writeback']),normalizers['inner'])
        curve.append(dict(round=round_id,epoch=epoch,inner=metric,updates=updates,block_exposures=exposures))
        if metric<best:
            best=metric;torch.save(tensors(model),path)
    if cfg.get('transfer') or cfg['name']=='native':
        torch.save(tensors(model),path)
    else:
        check(0,0) if isinstance(model,Conv) else None
        for round_id in range(1,rounds+1):
            # Refresh the supervised states from this policy. No surrogate cached B is substituted.
            bank=sample(task,'train',model,native,cfg['writeback'])
            if isinstance(model,Conv):
                h=torch.cat([v[0] for v in bank]);b=torch.cat([v[1] for v in bank]);y=torch.cat([v[6] for v in bank])
                weight=h.new_tensor([1/normalizers['train'][v[-1]] for v in bank])
                epochs=12 if rounds==3 else 36
                for epoch in range(1,epochs+1):
                    for ix in np.array_split(gen.permutation(ntrain),int(np.ceil(ntrain/12))):
                        z=b[ix]+model.delta(h[ix],b[ix],None,None,0)
                        loss=((z-y[ix]).square().mean((1,2,3,4))*weight[ix]).mean()
                        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.net.parameters(),2)
                        opt.step();updates+=1;exposures+=len(ix)
                    if epoch in (epochs//2,epochs):
                        check(round_id,epoch)
                model.net.load_state_dict(torch.load(path)['state'])
            else:
                # Same fixed exposure to sampled pixels for all domains and all decoders.
                g=rhs=None
                for h,b,anchor,st,k,z,y,d in bank:
                    ix=gen.choice(2048,1024,replace=False)
                    x=model.features(h,b,anchor,st,k)[ix].double()
                    v=matrix((y-b)/.02)[ix].double()
                    w=.0004/normalizers['train'][d]/(len(ix)*ntrain)
                    cov=w*(x.T@x);cross=w*(x.T@v)
                    g=cov if g is None else g+cov
                    rhs=cross if rhs is None else rhs+cross
                if round_id==1:total_g,total_rhs=g,rhs
                else:total_g+=g;total_rhs+=rhs
                scale=total_g.diagonal().mean()*1e-4
                model.gram=total_g/round_id+torch.eye(len(g),device=g.device)*scale/round_id
                model.weights=torch.linalg.solve(model.gram,total_rhs/round_id).float()
                updates+=1;exposures+=len(bank);check(round_id,1)
    torch.cuda.synchronize()
    save(folder/'fit.json',dict(task=task,config=cfg,seed=seed,curve=curve,updates=updates,block_exposures=exposures,
                        seconds=time.perf_counter()-tic,training_and_selection_native_calls=native.calls,
                        checkpoint=digest(path),gradient='detached per-block supervised targets',
                        torch=str(torch.__version__)))
    return restore(task,cfg,seed,path)
