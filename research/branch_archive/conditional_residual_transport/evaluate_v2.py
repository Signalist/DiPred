"""Held-out evaluation: all field methods answer every query with the same members."""
import argparse
import numpy as np
import pandas as pd
import torch
from common import load
from law import Law,matrix,gaussian,pin
from fit_state import device,load_split
from state_data import Native
from scoring import empirical_crps,empirical_metrics
from queries import ROOT,query,linear_weights,proxy

class Evaluator:
    def __init__(self,group):
        self.group=group
        self.out=[]
        self.fields=[]
        self.stat=torch.load(ROOT/'audit_scalar.pt',map_location='cuda')
        self.priors={k:Law(k) for k in ['independent','separable','joint']}
        centered=Law('joint')
        centered.cy=self.stat['centered']['cy']
        centered.tx=self.stat['centered']['tx']
        centered.chol=[torch.linalg.cholesky(k) for k in (centered.cy,centered.tx)]
        self.priors['centered_joint']=centered
        self.weights=linear_weights('cuda')
        if group=='native':self.native=Native()
        if group=='flow':
            from transport import load_flow
            self.models={a:load_flow(a) for a in ['white','correlated']}

    def scores(self,meta,name,k,truth,crps,lo,hi):
        vals=torch.stack((truth,crps,crps/self.stat['query_unit'][:truth.shape[-1]],pin(truth,hi),hi-lo,((lo<=truth)&(truth<=hi)).float(),lo,hi),-1).cpu().numpy()
        for r,seq in zip(meta,vals):
            self.out.extend(dict(**r,arm=name,members=k,query=i+1,truth=t,crps=c,normalized_crps=nc,pin95=p,width90=w,cov90=cov,q05=l,q95=h) for i,(t,c,nc,p,w,cov,l,h) in enumerate(seq))

    def ensemble(self,meta,name,draws,e,sizes,case=False):
        t=query(e)
        predictions=query(draws)
        for k in sizes:
            q=predictions[:k]
            lo,hi=torch.quantile(q,q.new_tensor([.05,.95]),dim=0)
            self.scores(meta,name,k,t,empirical_crps(q,t),lo,hi)
            if k in [4,8,32,64] and name not in ('prior_ranks','flow_ranks','affine'):
                fields=empirical_metrics(draws[:k],e,full=(k==32))
                mean=draws[:k].mean(0)
                base=e.square().flatten(1).mean(1)
                dot=(e*mean).flatten(1).mean(1)
                power=mean.square().flatten(1).mean(1)
                err=mean-e
                ms=err.square().mean((1,3,4))
                fields.update(base=base,dot=dot,power=power,first=ms[:,0],early=ms[:,:5].mean(1),late=ms[:,-5:].mean(1),mean_field=err.mean(2).square().mean((1,2,3)),dynamic=(err-err.mean(2,keepdim=True)).square().flatten(1).mean(1))
                if not torch.allclose(base+power-2*dot,fields['point_mse'],rtol=2e-5,atol=1e-9):raise ValueError('energy identity')
                self.fields.extend(dict(**r,arm=name,members=k,**d) for r,d in zip(meta,pd.DataFrame({a:v.cpu().numpy() for a,v in fields.items()}).to_dict('records')))
        if case:
            np.savez_compressed(ROOT/f'case_{name}.npz',truth=e[0].cpu().numpy(),member=draws[0,0].cpu().numpy(),mean=draws[:32,0].mean(0).cpu().numpy(),queries=predictions[:,0].cpu().numpy())

    def analytic(self,meta,name,law,s,e,shift=0.):
        w=matrix(s[:,None]*self.weights)
        sd=((law.cy@w@law.tx)*w).sum((-1,-2)).clamp_min(1e-18).sqrt()
        t=query(e)[:,:5]
        m=query(shift)[:,:5] if isinstance(shift,torch.Tensor) else torch.zeros_like(t)
        self.scores(meta,name,0,t,gaussian(t-m,sd),m-1.644853627*sd,m+1.644853627*sd)

    def scalar(self,meta,s,e):
        q=query(e)
        p=proxy(s)
        values=p[:,None]*self.stat['scalar_values']
        cum=self.stat['scalar_cdf'].T.contiguous()
        weights=cum.diff(dim=1,prepend=torch.zeros_like(cum[:,:1])).T
        crps=((q[:,None]-values).abs()*weights).sum(1)-(values*weights*(2*cum.T-weights-1)).sum(1)
        ix=torch.searchsorted(cum,cum.new_tensor([.05,.95]).expand(len(cum),2).contiguous())
        ends=self.stat['scalar_values'].T.gather(1,ix)
        self.scores(meta,'scalar_empirical',0,q,crps,p*ends[:,0],p*ends[:,1])
        sd=(p*self.stat['scalar_sd'])[:,:5]
        self.scores(meta,'scalar_gaussian',0,q[:,:5],gaussian(q[:,:5],sd),-1.644853627*sd,1.644853627*sd)

    def run(self,role):
        data=load(role)
        if self.group=='native':
            raw=load_split(role)
            assert raw['rows']==data['rows']
        for j in range(0,len(data['rows']),2):
            sl=slice(j,j+2)
            meta=[dict(split=role,**r) for r in data['rows'][sl]]
            z,e,v=[data[key][sl].cuda() for key in ('z','e','base')]
            s=self.priors['separable'].scale(z)
            seed=15004+j
            if self.group=='base':
                self.scalar(meta,s,e)
                for name,law in self.priors.items():
                    self.analytic(meta,name,law,s,e)
                    samples=law.sample(s,64,torch.Generator(device='cuda').manual_seed(seed))
                    self.ensemble(meta,name,samples,e,[8,32,64],case=name=='separable' and role=='source_selection' and j==0)
                    if name=='centered_joint':
                        self.analytic(meta,'centered_plus_train_bias_diagnostic',law,s,e,s*self.stat['mean'])
            elif self.group=='flow':
                from transport import draw
                for arm,net in self.models.items():
                    law=self.priors['independent' if arm=='white' else 'separable']
                    source=law.sample(s,64,torch.Generator(device='cuda').manual_seed(seed))
                    samples=torch.cat([draw(net,z,s,b,4) for b in source.split(4)])
                    self.ensemble(meta,arm,samples,e,[8,32,64],case=role=='source_selection' and j==0)
                    if arm=='correlated':
                        src,gen=source[:32],samples[:32]
                        # Equal member sets at every grid point for the marginal-matched control.
                        self.ensemble(meta,'flow_ranks',src.sort(0).values.gather(0,gen.argsort(0).argsort(0)),e,[32])
                        self.ensemble(meta,'prior_ranks',gen.sort(0).values.gather(0,src.argsort(0).argsort(0)),e,[32])
                        scale=gen.std(0)/src.std(0).clamp_min(1e-10)
                        self.ensemble(meta,'affine',gen.mean(0)+(src-src.mean(0))*scale,e,[32])
            else:
                x=raw['x'][sl].cuda()
                h=(x-self.native.mean)/self.native.std
                samples=[]
                for i in range(4):
                    pred=self.native.net.rollout(h.repeat(8,1,1,1,1),seed=200000+4*j+i,sign=1)*self.native.std+self.native.mean
                    samples.append(pred.reshape(8,*x.shape)-v)
                self.ensemble(meta,'native',torch.cat(samples),e,[1,4,8,32])
                self.ensemble(meta,'native_zero',(raw['b'][sl].cuda()-v)[None],e,[1])
        for name,records in [('queries',self.out),('fields',self.fields)]:
            pd.DataFrame(records).to_csv(ROOT/f'{self.group}_{role}_{name}.csv.gz',index=False)
            records.clear()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('group',choices=['base','native','flow'])
    p.add_argument('roles',nargs='+',choices=['source_selection','development','historical'])
    a=p.parse_args()
    device()
    with torch.inference_mode():
        scorer=Evaluator(a.group)
        for role in a.roles:
            scorer.run(role)
            print(a.group,role,flush=True)
