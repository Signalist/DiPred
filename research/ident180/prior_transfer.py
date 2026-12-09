"""Preconfirmation diagnostic. Transfer, without retraining, the learned prior to the exact solver."""
from .common import *
from .bfit import bank
from .estimator import Estimator,update_rule
from research.transfer180.online import objective

@torch.no_grad()
def screen():
    evidence=[]
    for seed in SEEDS:
        setup(seed);net=Estimator(seed);data=bank(seed,'dev')
        for variant,mode,prior in [('cum','cum',net.prior),('exact','exact',net.prior),
                ('cum_with_next_prior','cum',torch.load(parameters('B','prior_next',seed)/'model.pt',map_location='cuda')['prior']),
                ('exact_with_next_prior','exact',torch.load(parameters('B','prior_next',seed)/'model.pt',map_location='cuda')['prior'])]:
            theta=net.base;hist=[]
            for k in range(9):
                g=data['g'][:,k,...,:6,:6];q=data['q'][:,k,...,:6];y2=data['v'][:,k]
                value=objective(g,q,y2,theta).mean((-1,-2))*UNIT**2
                for r,v in zip(rows('dev'),value):evidence.append(dict(variant=variant,seed=seed,file=r['file'],domain=r['domain'],start=r['start'],k=k,risk=float(v)))
                if k<8:
                    hist.append((g,q));theta=update_rule(mode,hist,net.base,theta,prior)
    d=pd.DataFrame(evidence).groupby(['domain','file','variant']).risk.mean().unstack('variant').groupby('domain').mean()
    out={}
    for name in d:
        ratios=d[name]/d['cum']
        out[name]=dict(domains=d[name].to_dict(),J=float(ratios.mean()),worst=float(ratios.max()))
    improve_both=max(float((d.exact_with_next_prior/d[base]).mean()) for base in ('exact','cum_with_next_prior'))
    next_step=out['exact_with_next_prior']['worst']<=1.02 and (out['exact_with_next_prior']['J']<=.95 or improve_both<=.98)
    save(CACHE/'prior-transfer.json',dict(stage='development sufficient-statistic diagnostic only',methods=out,ratio_to_both=improve_both,investigate=next_step))
if __name__=='__main__':screen()
