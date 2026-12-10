"""Low-dimensional learned counterexample: can a single window-wide S/Q mixing weight suffice?"""
import argparse,json,os
import numpy as np
import pandas as pd
import torch
from torch import nn
from bank_twelve import AugmentedLibrary
from dense_combine import loader,weights
from combine_data import ROOT,device
NAMES=('history_step','q_s_disagreement','q_continuity','q_variation','s_variation','q_s_increment_corr','mean_disagreement_fraction','direction_vs_last')
def descriptor(x,q,s):
    def ip(a,b):return (a*b).flatten(1).mean(1)
    def ms(a):return ip(a,a)
    m=x.mean(2,keepdim=True);activity=ms(x-m).clamp_min(4e-6);d=q-s
    def logrel(a):return ((ms(a)+1e-12)/activity).log().clamp(-25,25)
    def corr(a,b):return ip(a,b)/(ms(a)*ms(b)).clamp_min(1e-24).sqrt()
    return torch.stack([logrel(x.diff(dim=2)),logrel(d),logrel(q[:,:,:1]-x[:,:,-1:]),logrel(q-q.mean(2,keepdim=True)),logrel(s-s.mean(2,keepdim=True)),corr(q.diff(dim=2),s.diff(dim=2)),(ms(d.mean(2,keepdim=True))/ms(d).clamp_min(1e-12)).clamp(0,1),corr(d,s-x[:,:,-1:])],-1),activity

@torch.inference_mode()
def table(role):
    lib=AugmentedLibrary();xs=[];stats=[];rows=[]
    for raw,ids in loader(role):
        x,b,v,y=[raw[k].cuda() for k in ('x','b','v','y')]
        arr,_,_=lib(x,b,v);q,s,h,e=(arr[:,:,i] for i in (10,11,8,9))
        z,u=descriptor(x,q,s);d=q-s
        vals=torch.stack([(s-y).square().flatten(1).mean(1),(d*(y-s)).flatten(1).mean(1),d.square().flatten(1).mean(1),u,*[(o-y).square().flatten(1).mean(1) for o in (q,s,h,e)]],-1)
        xs.append(z.cpu());stats.append(vals.cpu());rows.extend(ids)
    return torch.cat(xs),torch.cat(stats),rows

@torch.no_grad()
def val(theta,va,n,mu,std):
    rates=[];metrics={}
    for role,(x,r,rows) in va.items():
        p=(theta[0]+((x[:,:n]-mu)/std)@theta[1:]).sigmoid()
        score=r[:,0]-2*p*r[:,1]+p.square()*r[:,2]
        df=pd.DataFrame(rows).join(pd.DataFrame(r[:,4:].numpy(),columns=['q','s','h','e'])).assign(p=score.numpy())
        means=df.groupby(['domain','file'])[['p','q','s','e','h']].mean().groupby('domain').mean()
        obj=means.p/means[['q','s','e','h']].min(1)
        rates.append(float(obj.mean()))
        metrics.update({role+'/'+d:dict(mse=float(means.p[d]),ratio=float(obj[d])) for d in means.index})
    return float(np.log(rates).mean()),metrics
def fit(tag):
    device();tr={r:table(r) for r in (('fit','sim_fit') if tag=='multi' else ('fit',))}
    va={r:table(r) for r in (('source_selection','sim_validation') if tag=='multi' else ('source_selection',))}
    out={'features':NAMES,'arms':{},'training':'Full-batch file/domain-equal physical MSE divided by observed X temporal variance, equal source masses.'}
    trace=[]
    for name,n in [('constant',0),('activity',1),('disagreement',2),('full',8)]:
        x=torch.cat([v[0][:,:n] for v in tr.values()])
        r=torch.cat([v[1] for v in tr.values()])
        p=torch.tensor(np.concatenate([weights(d[2])/len(tr) for d in tr.values()]),dtype=torch.float32)
        mu=(x*p[:,None]).sum(0);std=((x-mu).square()*p[:,None]).sum(0).sqrt().clamp_min(.05)
        theta=nn.Parameter(torch.zeros(n+1));opt=torch.optim.Adam([theta],lr=.04)
        best=np.inf
        for i in range(401):
            if i in (0,10,30,100,200,400):
                score,metric=val(theta,va,n,mu,std)
                trace.append(dict(arm=name,step=i,score=score,domains=json.dumps(metric)))
                if score<best:
                    best=score;out['arms'][name]=dict(theta=theta.detach().tolist(),mu=mu.tolist(),std=std.tolist(),step=i,criterion=score,source=metric)
            if i==400:break
            a=(theta[0]+((x-mu)/std)@theta[1:]).sigmoid()
            loss=(p*((r[:,0]-2*a*r[:,1]+a.square()*r[:,2])/r[:,3])).sum()
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    pd.DataFrame(trace).to_csv(ROOT/f'scalar_{tag}_curve.csv',index=False)
    (ROOT/f'scalar_{tag}.json').write_text(json.dumps(out,indent=2)+'\n')
    print(tag,{k:(v['step'],v['criterion']) for k,v in out['arms'].items()},flush=True)

class Scalar:
    def __init__(self,track='multi'):
        self.arms=json.loads((ROOT/f'scalar_{track}.json').read_text())['arms']
        self.lib=AugmentedLibrary()
    def from_issued(self,x,q,s):
        z,_=descriptor(x,q,s);out={};alpha={}
        for k,r in self.arms.items():
            v=x.new_tensor(r['theta']);n=len(v)-1
            a=(v[0]+((z[:,:n]-z.new_tensor(r['mu']))/z.new_tensor(r['std']))@v[1:]).sigmoid()
            out['scalar_'+k]=s+a[:,None,None,None,None]*(q-s);alpha['scalar_'+k]=a
        return out,alpha
    @torch.inference_mode()
    def __call__(self,x,b,v):
        arr,_,_=self.lib(x,b,v);return self.from_issued(x,arr[:,:,10],arr[:,:,11])[0]

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('track',choices=['matched','multi']);fit(ap.parse_args().track)
