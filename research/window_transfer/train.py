"""Full-epoch fitting on the frozen strong head's physical residual error."""
import hashlib,sys,time
import numpy as np
import pandas as pd
import torch
from .common import *
from .model import SPECS,Increment,predict_increment

GRID=('PD','PF','GD','GF')
CONTROLS=('none','always','bias','observed','oldB','latent','linear','single')


class Samples:
    def __init__(self,role):
        (h,b,y),self.ids,p,t=stream(role)
        self.h,self.b,self.y=h,b,y
        self.args=inputs(h,b,y,p,t)
        self.by_seed={}
    def target(self,seed):
        if seed not in self.by_seed:
            base=self.b+frozen(self.h,self.b,seed)
            self.by_seed[seed]=self.y-base
        return self.by_seed[seed]
    def subset(self,idx):
        return tuple(a[idx] for a in self.args)


def path(arm,seed):
    return OUT/'fits'/arm/str(seed)


def restored(arm,seed):
    folder=path(arm,seed);rec=read_json(folder/'fit.json')
    assert digest(folder/'best.pt')==rec['sha']
    net=Increment(arm).to(DEVICE)
    net.load_state_dict(torch.load(folder/'best.pt',map_location=DEVICE))
    return net.eval()


@torch.no_grad()
def validate(net,va,seed):
    e=va.target(seed);vals=[]
    for idx in torch.arange(len(e),device=DEVICE).split(8):
        d=predict_increment(net,*va.subset(idx))
        vals.extend((e[idx]-d).double().square().mean((1,2,3,4,5)).cpu().tolist())
    return float(pd.Series(vals).groupby([r[0] for r in va.ids]).mean().mean())


def fit(arm,seed,tr,va):
    dest=path(arm,seed);dest.mkdir(exist_ok=True,parents=True)
    if (dest/'fit.json').exists():return read_json(dest/'fit.json')
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    net=Increment(arm).to(DEVICE)
    opt=torch.optim.AdamW(net.parameters(),lr=.0004,weight_decay=.0001)
    e=tr.target(seed);batch=16
    native_loss=validate(net,va,seed)
    curve=[dict(epoch=0,validation=native_loss)]
    best=native_loss;selected=0;orders=[];updates=0;seconds=0.;grads=[]
    torch.save(net.state_dict(),dest/'best.pt')
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(1,101):
        ix=rng.permutation(len(e))
        assert len(set(ix))==len(e)
        orders.append(hashlib.sha256(ix.tobytes()).hexdigest())
        loss_sum=0.;lr=opt.param_groups[0]['lr'];sync();tic=time.perf_counter()
        for ids in torch.as_tensor(ix,device=DEVICE).split(batch):
            d=predict_increment(net,*tr.subset(ids))
            loss=((e[ids]-d)/.02).square().mean()
            opt.zero_grad(set_to_none=True);loss.backward()
            if updates in (0,1,9):
                grads.append({n:float(p.grad.norm()) if p.grad is not None else 0. for n,p in net.named_parameters()})
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
            loss_sum+=float(loss.detach())*.02**2*len(ids);updates+=1
        sync();seconds+=time.perf_counter()-tic
        score=validate(net,va,seed)
        assert np.isfinite(score)
        curve.append(dict(epoch=epoch,training=loss_sum/len(e),validation=score,lr=lr))
        if score<best:
            best=score;selected=epoch;torch.save(net.state_dict(),dest/'best.pt')
        if epoch in (20,50):
            early=min(c['validation'] for c in curve if c['epoch']<=epoch-epoch//4)
            if best>=early*(1-.0025):break
            opt.param_groups[0]['lr']*=.4
    rec=dict(arm=arm,seed=seed,params=sum(p.numel() for p in net.parameters()),n=len(e),files=len(set(r[0] for r in tr.ids)),
             n_valid=int(tr.args[4].sum()),epochs=epoch,selected=selected,coverage=1.,updates=updates,exposures=len(e)*epoch,
             seconds=seconds,peak_bytes=torch.cuda.max_memory_allocated(),base_validation=native_loss,mse=best,
             curve=curve,orders=orders,initial_gradients=grads,sha=digest(dest/'best.pt'),
             c0=digest(data.OUT/'C'/'200'/'direct0'/str(seed)/'best.pt'))
    save_json(dest/'fit.json',rec)
    print(arm,seed,epoch,selected,round(100*(1-best/native_loss),3),'%',round(seconds,1),'s',flush=True)
    return rec


def study():
    tr,va=Samples('fit'),Samples('selection')
    for seed in SEEDS:
        for arm in GRID:fit(arm,seed,tr,va)
    for seed in SEEDS:
        for arm in CONTROLS:fit(arm,seed,tr,va)
    def scores(arm):
        return np.array([read_json(path(arm,s)/'fit.json')['mse'] for s in SEEDS])
    base=np.array([read_json(path('none',s)/'fit.json')['base_validation'] for s in SEEDS])
    direct={'C0':base,'none':scores('none'),'always':scores('always')}
    ref=min(direct,key=lambda a:direct[a].mean())
    loop=scores('single').mean()<min(scores('latent').mean(),scores('GF').mean())
    repeat=['two']+(['four'] if loop else [])
    for arm in repeat:
        for seed in SEEDS:fit(arm,seed,tr,va)
    reference=direct[ref]
    use_online=bool(scores('GF').mean()<reference.mean()*.9975 and sum(scores('GF')<reference)>=2)
    all_arms=list(GRID+CONTROLS)+repeat
    lock=dict(parent=read_json(HERE/'protocol.json')['parent'],protocol=digest(HERE/'protocol.json'),
              panels=digest(OUT/'panels.json'),fair_ref=ref,allow_A1=use_online,four_gate=bool(loop),
              loop_choice=min(['single']+repeat,key=lambda a:scores(a).mean()),
              val={a:scores(a).tolist() for a in all_arms},base=base.tolist(),arms=all_arms,
              weights={str((path(a,s)/'best.pt').relative_to(OUT)):digest(path(a,s)/'best.pt') for a in all_arms for s in SEEDS})
    save_json(OUT/'freeze.json',lock)
    print('frozen',ref,use_online,loop,flush=True)

if __name__=='__main__':
    setup();study()
