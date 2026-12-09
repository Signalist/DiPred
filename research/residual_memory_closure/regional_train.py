"""Whiten time details, fit physical residuals and optimize gates on measured source data."""
import argparse
import pandas as pd
import torch
from research.residual_autoresearch.measured import collect
from research.residual_autoresearch.window import Foundation,DifferentiableNative
from research.residual_autoresearch.data import long_fit
from .common import MODELS,OUT,SEEDS,job,save_model,ck_name,sha,objective,rel_mse
from .regional import Regional,cells


@torch.no_grad()
def moments(net,data):
    _,h,b,p,_,y=data
    gram=torch.zeros(16,240,240,device=h.device,dtype=torch.float64)
    for i in range(0,len(h),4):
        s=slice(i,i+4);x,_=net.features(h[s],b[s],p[s]);t=cells(((y[s]-p[s])/.02).flatten(1,2))
        z=torch.cat([x,t],-1).double();gram+=z.transpose(1,2)@z
    return gram

def solve(gram,lam,tied):
    if tied:gram=gram.sum(0,keepdim=True)
    xx=gram[:,:200,:200];diag=xx.diagonal(dim1=1,dim2=2)
    penalty=torch.diag_embed(lam*(diag+diag.mean(1,keepdim=True)*.001)+1e-7)
    return torch.linalg.solve(xx+penalty,gram[:,:200,200:]).float().expand(16,-1,-1)

@torch.no_grad()
def evaluate(net,data,split):
    _,h,b,p,_,y=data;out=[]
    for i in range(0,len(y),8):
        s=slice(i,i+8);q,*_=net.correct(h[s],b[s],p[s]);out.append(q-y[s])
    z=torch.cat(out);vals=[]
    for e in (z[:split],z[split:]):vals.extend(float(v) for v in rel_mse(e,torch.zeros_like(e)))
    return vals


def train(k,seed,fit,val,split,fullgram):
    name=ck_name("direct",k,seed,32);dest=MODELS/(name+".pt")
    if dest.exists():return fullgram
    cfg=dict(task="direct",kind=k,width=32,seed=seed,simple=SEEDS[seed],gate_steps=600,reg=[.02,.12],selection="validation dynamic")
    with job(name,"direct-FULL","train",cfg) as stat:
        torch.manual_seed(seed);net=Regional(k).cuda()
        gram=fullgram if k=="RTIED" and fullgram is not None else moments(net,fit)
        if k=="RFULL":fullgram=gram
        ref=evaluate(net,val,split);best=float("inf");rows=[]
        for lam in cfg["reg"]:
            net.w.copy_(solve(gram,lam,k=="RTIED"));v=evaluate(net,val,split)
            metric=(v[1]/ref[1]+v[3]/ref[3])/2
            rows.append(dict(step=-1,ridge=lam,a_mse=v[0],a_dynamic=v[1],c_mse=v[2],c_dynamic=v[3],relative=metric))
            if metric<best:best=metric;reg=lam
        net.w.copy_(solve(gram,reg,k=="RTIED"));cfg["ridge"]=reg
        save_model(net,name,seed,dict(cfg,best_step=0))
        _,h,b,p,_,y=fit
        gen=torch.Generator().manual_seed(7001+seed);opt=torch.optim.AdamW(net.gain.parameters(),lr=.001)
        losses=[]
        for i in range(1,601):
            ids=torch.randint(len(h),(8,),generator=gen)
            q,*_=net.correct(h[ids],b[ids],p[ids]);l=objective(q,y[ids]);opt.zero_grad();l.backward();opt.step();losses.append(float(l))
            if i in (100,300,600):
                v=evaluate(net,val,split);metric=(v[1]/ref[1]+v[3]/ref[3])/2
                rows.append(dict(step=i,ridge=reg,train=sum(losses)/len(losses),a_mse=v[0],a_dynamic=v[1],c_mse=v[2],c_dynamic=v[3],relative=metric));losses=[]
                if metric<best:best=metric;save_model(net,name,seed,dict(cfg,best_step=i))
        pd.DataFrame(rows).to_csv(OUT/("curve-"+name+".csv"),index=False)
        stat.update(result=dest.name,sha256=sha(dest),best=best,reg=reg)
        print(name,rows,flush=True)
    return fullgram

def main():
    raw=long_fit()
    for seed in SEEDS:
        native=DifferentiableNative();base=Foundation("lttta",SEEDS[seed],native)
        with job("RSOURCE-"+str(seed),"source","sampling",dict(seed=seed,simple=SEEDS[seed]),300) as stat:
            fit,_=collect("fit",base,raw);val,split=collect("validation",base,None);stat["calls"]=native.calls
        gram=None
        for k in ("RPOOL","RFULL","RTIED"):gram=train(k,seed,fit,val,split,gram)
if __name__=="__main__":main()

