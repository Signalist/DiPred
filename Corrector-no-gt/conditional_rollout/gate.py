"""Source-only controls for the selected scalar gate, including the future cost of a single decision."""
import json
import numpy as np
import pandas as pd
import torch
from reliability.backbone import configure
from long_piv import backbone
from .data import dataset,array,OUT,WEIGHTS,save
from .center import unit
from .adapt import Plan,correct,tensors
from .policy import stage

def design(role):
    rows=dataset(role);source=tensors();parts=[]
    for j in range(0,len(rows),6):
        r=rows[j:j+6];x=array(r,'x')
        parts.append(Plan(x,source,1200,[v['file'] for v in r] if role=='fit' else None,['ordered']))
    p=parts[0]
    for k in ('x','basis','unit','misfit','spread','support'):
        setattr(p,k,torch.cat([getattr(h,k) for h in parts]))
    p.paths={'ordered':torch.cat([k.paths['ordered'] for k in parts])}
    return p,array(rows,'y'),rows

def train(net,p,y,fixed):
    k=torch.full((1 if fixed else 5,),.15,device='cuda',requires_grad=True)
    opt=torch.optim.Adam([k],lr=.025);rng=np.random.default_rng(909)
    for i in range(100):
        ids=rng.integers(len(p.x),size=6);h=p.x[ids];denom=unit(h);span=1200 if i%5==4 else 200
        weights=np.ones(span//20)
        if span==200:weights[-2:]+=2
        weights/=weights.sum();loss=0.;opt.zero_grad(set_to_none=True)
        for j,t in enumerate(range(0,span,20),1):
            b=net(h);ref=p.paths['ordered'][ids,:,t:t+20]
            g=p.support[ids]*k[0 if fixed else stage(t)].clamp(-.5,1.25)
            h=b+g[:,None,None,None,None]*(ref-b)
            err=(h-b)-(y[ids,:,t:t+20]-b);loss=loss+weights[j-1]*(err.square()/denom).mean()
            if j%10==0:loss.backward();loss=0.;h=h.detach()
        torch.nn.utils.clip_grad_norm_([k],.3);opt.step()
        with torch.no_grad():k.clamp_(-1.5,1.5)
        if i==69:opt.param_groups[0]['lr']=.008
        if i==89:opt.param_groups[0]['lr']=.003
    return k.detach()

@torch.no_grad()
def evaluate(net,p,y,rows,seed,fits):
    cfg=json.loads((WEIGHTS/f'adaptblend_{seed}.json').read_text())
    k=torch.tensor(cfg['weights'],device='cuda')
    hist={a:p.x for a in ('fixed','lead','state','native')}
    scores=[];fork=[]
    def state(b,t):
        return correct(b,p.paths['ordered'][:,:,t:t+20],p.basis,p.unit,p.misfit,p.spread,p.support,k,t,'blend',detail=True)
    for t in range(0,1200,20):
        ref=p.paths['ordered'][:,:,t:t+20]
        for arm in hist:
            b=net(hist[arm])
            if arm=='state':
                v,_,_,g=state(b,t)
                if t in (0,40,100,160,380,760):
                    # Freeze the policy afterwards. Intervene only on this one decision.
                    trajectories=[[s] for s in (b,v)]
                    for future in range(t+20,t+100,20):
                        for path in trajectories:path.append(state(net(path[-1]),future)[0])
                    truth=y[:,:,t:t+100]
                    z=[(torch.cat(path,2)-truth).square().mean((1,3,4)) for path in trajectories]
                    for i,r in enumerate(rows):
                        fork.append(dict(seed=seed,file=r['file'],start=r['start'],first=t+1,g=float(g[i,0]),
                                         off20=float(z[0][i,:20].mean()),on20=float(z[1][i,:20].mean()),
                                         off100=float(z[0][i].mean()),on100=float(z[1][i].mean())))
            else:
                alpha=0 if arm=='native' else fits[arm][0 if arm=='fixed' else stage(t)].clamp(-.5,1.25)
                v=b+(ref-b)*(p.support*alpha)[:,None,None,None,None]
            mse=(v-y[:,:,t:t+20]).square().mean((1,2,3,4)).tolist()
            scores.extend(dict(seed=seed,file=r['file'],start=r['start'],first=t+1,arm=arm,mse=e) for r,e in zip(rows,mse))
            hist[arm]=v
    return scores,fork

def main():
    configure();p,y,_=design('fit');dev,dy,rows=design('dev');w=[];f=[]
    for s in (7,42,109):
        net=backbone.load('cylinder',s)
        fits={a:train(net,p,y,a=='fixed') for a in ('fixed','lead')}
        save(OUT/f'gate_source_fit_{s}.json',{a:v.tolist() for a,v in fits.items()})
        res,probe=evaluate(net,dev,dy,rows,s,fits);w+=res;f+=probe
    pd.DataFrame(w).to_csv(OUT/'gate_source_windows.csv.gz',index=False)
    pd.DataFrame(f).to_csv(OUT/'gate_source_impulses.csv.gz',index=False)

if __name__=='__main__':main()
