"""Transport the measured deviation independently of the model's defect on a predicted reference."""
import argparse
import json
import time
import numpy as np
import torch
from reliability.backbone import configure
from long_piv import backbone
from .data import OUT,WEIGHTS,array,dataset,save
from .center import unit
from .memory import flatten,unflatten
from .policy import stage
from .adapt import Plan,tensors

MODES={'transport':('ordered','state'),'translead':('ordered','lead'),'transfixed':('ordered','fixed'),
       'tied':('ordered','tied'),'translevel':('level','state'),'transsym':('sym','state'),'transclock':('clock','state')}

def decompose(v,basis):
    flat=flatten(v)
    z=unflatten((flat@basis)@basis.transpose(1,2))
    return z,v-z

def step(b,shadow,ref,basis,u,misfit,support,k,t,setting,action='ordered'):
    anomaly=b-shadow;bias=shadow-ref
    a1,a2=decompose(anomaly,basis);b1,b2=decompose(bias,basis)
    dims=(1,2,3,4)
    ea=anomaly.square().mean(dims).clamp_min(1e-15);eb=bias.square().mean(dims).clamp_min(1e-15)
    cos=(anomaly*bias).mean(dims)/(ea*eb).sqrt()
    features=torch.stack([torch.ones_like(u),(misfit/.15-1).clamp(-1,2),
                          (eb.sqrt()/u/.13-1).clamp(-1,3),cos.clamp(-1,1)],1)
    idx=0 if setting=='fixed' else stage(t)
    g=(features@k[idx].T if setting in ('state','tied') else k[idx,:,0].expand(len(b),4)).clamp(-.4,1.25)
    if setting=='tied':g=torch.cat([g[:,:2],g[:,:2]],1)
    if action=='no_anomaly':g=torch.cat([torch.zeros_like(g[:,:2]),g[:,2:]],1)
    if action=='no_defect':g=torch.cat([g[:,:2],torch.ones_like(g[:,2:])],1)
    if action!='unconditional':g=1+(g-1)*support[:,None]
    # Around the native solution, g == (1,1,1,1) gives an exact no-op on unsupported prefixes.
    delta=sum(v*(gv-1)[:,None,None,None,None] for v,gv in zip((a1,a2,b1,b2),g.unbind(1)))
    mean=delta.mean(2,keepdim=True);d=delta-mean;c=b+mean
    if action=='block':d=torch.zeros_like(d)
    if action=='locked':c=b
    if action=='within_reverse':d=d.flip(2)
    if action=='within_shuffle':d=d[:,:,[7,14,1,18,5,12,3,16,9,0,17,4,13,8,19,2,11,6,15,10]]
    if action=='signminus':d=-d
    return c+d,c,d,g

@torch.no_grad()
def prepare(rows,assets,kinds,offset,horizon):
    all_data=[]
    for j in range(0,len(rows),5):
        part=rows[j:j+5]
        source=torch.cat([array(part,'x'),array(part,'y')],2)
        x=source[:,:,offset:offset+20].contiguous()
        p=Plan(x,assets,horizon,[r['file'] for r in part],kinds)
        record={a:getattr(p,a) for a in ('x','basis','misfit','unit','support','prefix_reference')}
        record.update(p.paths);record['truth']=source[:,:,offset+20:offset+20+horizon].contiguous();all_data.append(record)
    return {k:torch.cat([v[k] for v in all_data]) for k in all_data[0]}

@torch.no_grad()
def shadow_path(net,plan,kind):
    p=plan[kind];starts=plan['prefix_reference']
    if kind=='sym':starts=plan['x'].mean(2,keepdim=True).expand_as(starts)
    seq=torch.cat([starts,p[:,:,:-20]],2);n,c,t,h,w=seq.shape
    inp=seq.reshape(n,c,t//20,20,h,w).transpose(1,2).reshape(-1,c,20,h,w)
    out=torch.cat([net(b.contiguous()) for b in inp.split(20)])
    return out.reshape(n,t//20,c,20,h,w).transpose(1,2).reshape_as(p)

def fit(seeds,names):
    configure();rows=dataset('fit');assets=tensors();kinds=sorted({MODES[n][0] for n in names})
    # Three phase-separated starts from each source segment; only the first is needed for far horizons.
    long=prepare(rows,assets,kinds,0,1200)
    brief=[prepare(rows,assets,kinds,s,240) for s in (240,680)]
    short={k:torch.cat([(v[:,:,:240] if v.ndim==5 and v.shape[2]>240 else v)]+[b[k] for b in brief]) for k,v in long.items()}
    del brief
    for seed in seeds:
        net=backbone.load('cylinder',seed)
        pre={kin:[shadow_path(net,p,kin) for p in (short,long)] for kin in kinds}
        for name in names:
            kin,setting=MODES[name]
            k=torch.zeros(5,4,4,device='cuda')
            k[:,:,0]=torch.tensor([.65,.75,.2,.2],device='cuda');k.requires_grad_()
            opt=torch.optim.Adam([k],lr=.018);rng=np.random.default_rng(1071);logs=[];start=time.monotonic()
            for i in range(100):
                far=i%5==4;p=long if far else short;ss=pre[kin][int(far)]
                ix=rng.integers(len(p['x']),size=6);h=p['x'][ix];scale=unit(h)
                horizon=1200 if far else 200;weights=np.ones(horizon//20)
                if not far:weights[-2:]+=2.
                weights/=weights.sum();opt.zero_grad(set_to_none=True);loss=0.;risk=0.
                for j,t in enumerate(range(0,horizon,20),1):
                    b=net(h)
                    h=step(b,ss[ix,:,t:t+20],p[kin][ix,:,t:t+20],p['basis'][ix],p['unit'][ix],
                           p['misfit'][ix],p['support'][ix],k,t,setting)[0]
                    err=(h-b)-(p['truth'][ix,:,t:t+20]-b)
                    loss=loss+weights[j-1]*(err.square()/scale).mean()
                    if j%10==0:
                        risk+=float(loss.detach());loss.backward();h=h.detach();loss=0.
                torch.nn.utils.clip_grad_norm_([k],.25);opt.step()
                with torch.no_grad():k.clamp_(-1.5,1.5)
                if i==69:opt.param_groups[0]['lr']=.006
                if i==89:opt.param_groups[0]['lr']=.002
                logs.append(risk)
            save(WEIGHTS/f'{name}_{seed}.json',dict(weights=k.detach().tolist(),kind=kin,setting=setting,seed=seed))
            save(OUT/f'train_{name}_{seed}.json',dict(loss=logs,seconds=time.monotonic()-start))
            print(name,seed,round(time.monotonic()-start,2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seeds',nargs='+',type=int,default=[42,7,109])
    p.add_argument('--names',nargs='+',choices=MODES,default=list(MODES));a=p.parse_args();fit(a.seeds,a.names)
