"""Next-block supervised training of a small causal update on a fixed offline corrector."""
import time
import torch
from .baseline import Extended
from .common import *

WIDTH=6
UNIT=.02

def extended(task,kind,seed,online=0.):
    m=Extended(task,kind,seed)
    folder=RESULTS/'baseline'/task/kind/str(seed)
    path=folder/'model.pt'
    assert digest(path)==load(folder/'fit.json')['weight']
    m.net.load_state_dict(torch.load(path,map_location='cuda'))
    m.lr=online
    if online:
        m.initial={k:v.detach().clone() for k,v in m.net.state_dict().items()}
    m.reset()
    return m

def features(patch,h,b,anchor,state,k):
    c=patch.delta(h,b,anchor,state,k)
    recent=state[:,:,:20]
    if k:
        past=state[:,:,20:].reshape(len(h),2,k,2,20,32,64)
        mean_r=past[:,:,:,1].mean(2)
        previous_b=past[:,:,-1,0]-b
    else:mean_r=previous_b=torch.zeros_like(b)
    x=torch.stack([c,b-h[:,:,-1:],(h[:,:,-1:]-h.mean(2,keepdim=True)).expand_as(b),
                   recent,mean_r,previous_b],3)/UNIT
    return b+c,x.flatten(-2)

def stats(x,y):
    return (x@x.transpose(-2,-1)/x.shape[-1],(x*y.flatten(-2).unsqueeze(-2)).mean(-1),
            y.square().mean((-2,-1)))

def objective(g,r,v,t):
    return v-2*(t*r).sum(-1)+(t*(g@t.unsqueeze(-1)).squeeze(-1)).sum(-1)

def coefficients(g,r,prior,base,old,rate,retention):
    residual=r-(g@old.unsqueeze(-1)).squeeze(-1)
    step=torch.linalg.solve(g+prior,residual.unsqueeze(-1)).squeeze(-1)
    return base+retention*(old-base)+rate*step

def expand(logits):
    return logits.sigmoid().expand(2,4,-1).repeat_interleave(5,dim=-2)

def evolve(history,kind,base,theta,prior,rate,retention):
    if kind=='frozen':return base
    g,r=history[-1]
    old=theta if kind in ('cum','meta') else base
    if kind in ('prefix','window'):
        support=history if kind=='prefix' else history[-3:]
        g=torch.stack([item[0] for item in support]).mean(0)
        r=torch.stack([item[1] for item in support]).mean(0)
    return coefficients(g,r,prior,base,old,rate,retention)

class Online:
    use_prefix=True
    def __init__(self,seed,kind,trained=None):
        self.patch=extended('B','patch',seed)
        self.kind=kind;self.adapt=kind!='frozen'
        path=RESULTS/'baseline/B/calibrated'/str(seed)/'model.pt'
        assert digest(path)==load(path.parent/'fit.json')['weight']
        common=torch.load(path,map_location='cuda')
        self.base=common['theta'];self.prior=common['prior'];self.rate=.5;self.retention=1.
        if trained:
            params=torch.load(trained,map_location='cuda')
            self.rate=expand(params['lr']);self.retention=expand(params['retention'])
        self.reset()

    def reset(self):
        self.theta=self.base;self.history=[]
    def delta(self,h,b,anchor,state,k):
        z,x=features(self.patch,h,b,anchor,state,k)
        d=(x*self.theta.unsqueeze(-1)).sum(-2).reshape_as(b)
        return (z-b)+UNIT*d
    def update(self,h,b,anchor,state,k,y,z):
        if self.adapt:
            p,x=features(self.patch,h,b,anchor,state,k)
            g,r,_=stats(x,(y-p)/UNIT);self.history.append((g,r))
            self.theta=evolve(self.history,self.kind,self.base,self.theta,self.prior,self.rate,self.retention)

@torch.no_grad()
def records(seed,stage):
    patch=extended('B','patch',seed)
    path=CACHE/'projection'/str(seed)/(stage+'.pt')
    tag=load(RESULTS/'baseline/B/patch'/str(seed)/'fit.json')['weight']
    if path.exists():
        saved=torch.load(path)
        assert saved['patch']==tag and saved['source']==digest(HERE/'online.py')
        return [v.cuda() for v in saved['arrays']]
    assert stage in ('train','inner')
    rows,initial,targets=data(stage);native=Native()
    collected=[]
    for i,r in enumerate(rows):
        h=initial[i:i+1];a=h;st=torch.zeros_like(h);mature=[];parts=[]
        for k in range(9):
            b=native(h);p,x=features(patch,h,b,a,st,k)
            y=targets[i:i+1,k];parts.append(stats(x,(y-p)/UNIT))
            residual=y-b;mature.extend([b,residual]);st=torch.cat([residual]+mature,dim=2);h=y
        collected.append([torch.stack(vals,1) for vals in zip(*parts)])
    arrays=[torch.cat(v) for v in zip(*collected)]
    path.parent.mkdir(parents=True,exist_ok=True)
    torch.save(dict(arrays=[v.cpu() for v in arrays],patch=tag,source=digest(HERE/'online.py'),native_calls=native.calls),path)
    return arrays

def sample_weights(stage):
    rows=episodes(stage);s=training_scales('B',stage)
    return torch.tensor([UNIT**2/s[r['domain']] for r in rows],device='cuda',dtype=torch.float32)

def calibrate(seed):
    start=time.perf_counter();torch.cuda.reset_peak_memory_stats()
    g,r,v=records(seed,'train');w=sample_weights('train')
    avg=(g*w[:,None,None,None,None,None]).mean((0,1))
    rhs=(r*w[:,None,None,None,None]).mean((0,1))
    ridge=.015*avg.diagonal(dim1=-2,dim2=-1).mean().clamp_min(1e-5)
    eye=torch.eye(WIDTH,device='cuda')
    theta=torch.linalg.solve(avg+ridge*eye,rhs.unsqueeze(-1)).squeeze(-1)
    prior=.30*g.mean((0,1))+ridge*eye
    folder=RESULTS/'baseline/B/calibrated'/str(seed);folder.mkdir(parents=True,exist_ok=True)
    torch.save(dict(theta=theta,prior=prior),folder/'model.pt')
    g,r,v=records(seed,'inner')
    score=(objective(g,r,v,theta)*sample_weights('inner')[:,None,None,None]).mean().item()
    torch.cuda.synchronize()
    save(folder/'fit.json',dict(weight=digest(folder/'model.pt'),seconds=time.perf_counter()-start,
         peak_mib=torch.cuda.max_memory_allocated()/2**20,blocks=324,inner=score,
         train_inner_native_calls=486,offline_parent='extended patch',prior_ridge=ridge.item()))

def meta(seed,spec,folder):
    setup(seed);tic=time.perf_counter();torch.cuda.reset_peak_memory_stats()
    obj=Online(seed,'meta')
    shape=(1,1,1) if spec.get('shared') else (2,4,WIDTH)
    a=torch.nn.Parameter(torch.zeros(shape,device='cuda'))
    d=torch.nn.Parameter(torch.full((*shape[:2],1),1.4,device='cuda'))
    opt=torch.optim.Adam([a,d],lr=.05)
    arrays={s:records(seed,s) for s in ('train','inner')};weights={s:sample_weights(s) for s in arrays}
    def risk(stage,idx,mode):
        g,r,v=[z[idx] for z in arrays[stage]];theta=obj.base;history=[];loss=[]
        for k in range(8):
            history.append((g[:,k],r[:,k]))
            theta=evolve(history,'meta',obj.base,theta,obj.prior,expand(a),expand(d))
            j=k if mode=='support' else k+1
            loss.append(objective(g[:,j],r[:,j],v[:,j],theta))
        return (torch.stack(loss,1)*weights[stage][idx,None,None,None]).mean()
    folder.mkdir(parents=True,exist_ok=True);best=float('inf');curve=[]
    for epoch in range(61):
        if epoch:
            for idx in torch.randperm(len(weights['train']),device='cuda').split(9):
                loss=risk('train',idx,spec['objective'])
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if epoch%5==0:
            with torch.no_grad():
                val=risk('inner',slice(None),'next').item()
                curve.append(dict(epoch=epoch,inner_next=val,train=risk('train',slice(None),spec['objective']).item()))
                if val<best:
                    best=val;torch.save(dict(lr=a.detach().cpu(),retention=d.detach().cpu()),folder/'model.pt')
    torch.cuda.synchronize()
    save(folder/'fit.json',dict(spec=spec,seed=seed,curve=curve,seconds=time.perf_counter()-tic,
         peak_mib=torch.cuda.max_memory_allocated()/2**20,updates=240,query_blocks=60*36*8,
         extra_native_calls=0,shared_projection_calls=486,gradient='full eight causal parameter updates',
         weight=digest(folder/'model.pt')))
