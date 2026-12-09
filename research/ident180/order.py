"""Retrospective ordering of fixed, already mature sufficient statistics."""
from .bfit import bank
from .estimator import update_rule,Estimator,exact
from .common import *

def run(mode):
    out=[]
    for seed in SEEDS:
        z=bank(seed,'dev');net=Estimator(seed)
        for i,r in enumerate(rows('dev')):
            G=z['g'][i,...,:6,:6].double();q=z['q'][i,...,:6].double()
            base=net.base.double();prior=net.prior.double();hist=[]
            for k in range(8):
                hist.append((G[k],q[k]))
                def replay(arr):
                    t=base;trace=[]
                    for a in arr:
                        trace.append(a);t=update_rule(mode,trace,base,t,prior)
                    return t
                chronological=replay(hist);rev=replay(hist[::-1])
                amount=float((chronological-rev).square().mean().sqrt())
                if mode=='exact':
                    gs=torch.stack([x[0] for x in hist]).sum(0);qs=torch.stack([x[1] for x in hist]).sum(0)
                    res=((gs+prior)@chronological.unsqueeze(-1)).squeeze(-1)-qs-(prior@base.unsqueeze(-1)).squeeze(-1)
                    assert amount<1e-9 and float(res.abs().max())<1e-8
                else:res=None
                out.append(dict(seed=seed,file=r['file'],domain=r['domain'],start=r['start'],mature=k+1,
                                reverse_rms=amount,normal_eq_max=float(res.abs().max()) if res is not None else None))
    table=pd.DataFrame(out);f=CACHE/'diagnostic';f.mkdir(exist_ok=True)
    table.to_csv(f/(mode+'.csv.gz'),index=False)
    j=table[table.mature>=2].groupby(['domain','file']).reverse_rms.mean().groupby('domain').mean().mean()
    return dict(J=float(j),finite=bool(np.isfinite(j)),rows=len(table))
