"""Independent-draws cross-product estimate of population mean point risk."""
import json
import math
import numpy as np
import pandas as pd
from budget_lib import HERE,draw,restored,torch
from budget_scores import generator
from fit_state import device
from common import load
from law import Law

def test_integrator():
    class KnownBridge:
        def __init__(self,mean,ratio):
            self.mean,self.ratio=mean,ratio
        def encode(self,z,s):
            return z
        def adjustment(self,x,t,context):
            if self.mean==0. and self.ratio==1.:
                return torch.zeros_like(x)
            t=t.view(-1,1,1,1,1)
            # Conditional velocity for independent endpoints of variances 1,ratio^2
            # and means 0,mean, minus the unit-Gaussian analytic skip.
            slope=(t*self.ratio**2-(1-t))/(t.square()*self.ratio**2+(1-t).square())
            return (x-t*self.mean)*slope+self.mean-x*(2*t-1)/(t.square()+(1-t).square())
    gen=torch.Generator().manual_seed(2751)
    s=torch.tensor([.5,2.],dtype=torch.float64).reshape(-1,1,1,1,1)
    x0=torch.randn(32,2,1,1,1,1,generator=gen,dtype=torch.float64)*s
    z=s.flatten(1,2)
    records=[]
    for shift,ratio in [(0.,1.),(.7,1.8)]:
        errors=[]
        for nfe in [1,2,4,8,16,32,64,128]:
            obs=draw(KnownBridge(shift,ratio),z,s,x0,nfe)
            truth=ratio*x0+s*shift
            diff=float((obs-truth).square().mean().sqrt())
            errors.append(diff)
            records.append(dict(shift=shift,ratio=ratio,nfe=nfe,rms_error=diff,max_error=float((obs-truth).abs().max())))
        if shift==0:
            assert max(errors)==0.
        else:
            assert errors[-1]<.015 and all(a>b for a,b in zip(errors,errors[1:]))
    # Known population risk and variance, with a fixed target and repeated ensembles.
    samples=torch.randn(20000,32,generator=gen)*1.8+.7
    known=(.7-.2)**2+1.8**2/32
    mse=float((samples.mean(1)-.2).square().mean())
    assert abs(mse-known)<.012
    (HERE/'budget_numerical.json').write_text(json.dumps(dict(integrator=records,
            gaussian_mean_K32_expected=known,gaussian_mean_K32_MC=mse),indent=2)+'\n')

def flat(x):
    return x.flatten(1).mean(1)

@torch.inference_mode()
def run(locked=False):
    data=load('source_selection')
    z,e=data['z'].cuda(),data['e'].cuda()
    long,rep=[],[]
    info=json.loads((HERE/'budget_freeze.json').read_text()) if locked else dict(width=48)
    cases=[('correlated','separable')] if locked else [('correlated','separable'),('white','independent')]
    for arm,lawname in cases:
        prior=Law(lawname)
        net=restored(arm,info['width'],'full',4800 if locked else 2400)
        for j in range(0,len(z),2):
            sl=slice(j,j+2)
            zz,y=z[sl],e[sl]
            sy=prior.scale(zz)
            means=[]
            variances=[]
            for h in range(2):
                sums=torch.zeros_like(sy,dtype=torch.float64)
                sums2=torch.zeros_like(sums)
                g=generator(644001+100*j+h)
                for _ in range(16):
                    a=draw(net,zz,sy,prior.sample(sy,16,g),4)
                    sums+=a.sum(0,dtype=torch.float64)
                    sums2+=a.square().sum(0,dtype=torch.float64)
                mean=sums/256
                means.append(mean)
                variances.append(flat((sums2-256*mean.square())/255))
            ra,rb=means
            population=flat((ra-y)*(rb-y))
            direct=flat(y.square())
            variance=(variances[0]+variances[1])/2
            zero=draw(net,zz,sy,torch.zeros_like(sy)[None],4)[0]
            values=torch.stack([population,variance,direct,flat((zero-y).square()),flat((ra-y).square()),flat((rb-y).square()),
                                flat((zero-ra)*(zero-rb))],1).cpu().numpy()
            for r,vals in zip(data['rows'][sl],values):
                long.append(dict(**r,arm=arm,**dict(zip(['population_cross_mse','variance','direct','zero_mse',
                                 'highA_mse','highB_mse','zero_mean_cross_distance'],vals))))
            for h in range(8):
                a=draw(net,zz,sy,prior.sample(sy,32,generator(744001+j*100+h)),4)
                for k in [1,8,32]:
                    obs=flat((a[:k].mean(0)-y).square())
                    pred=population+variance/k
                    for r,(meas,exp) in zip(data['rows'][sl],torch.stack([obs,pred],1).cpu().tolist()):
                        rep.append(dict(**r,arm=arm,rep=h,k=k,observed=meas,predicted=exp))
            if j%10==0:
                print(arm,j,flush=True)
    prefix='budget_locked_' if locked else 'budget_'
    pd.DataFrame(long).to_csv(HERE/(prefix+'population_windows.csv.gz'),index=False)
    pd.DataFrame(rep).to_csv(HERE/(prefix+'mc_windows.csv.gz'),index=False)

if __name__=='__main__':
    device()
    test_integrator()
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('--locked',action='store_true')
    run(ap.parse_args().locked)
