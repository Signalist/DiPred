"""Pin source, baselines, audit outputs, data roles and measurements before any finish."""
import time
import torch
from .common import *
from .online import records, evolve, expand, objective, Online

def meta_gradient():
    obj=Online(42,'cum')
    g,r,v=[z[:2].double() for z in records(42,'train')]
    base=obj.base.double();prior=obj.prior.double()
    rate=torch.tensor(-.3,device='cuda',dtype=torch.double,requires_grad=True)
    def risk(logit):
        theta=base;history=[]
        for k in range(8):
            history.append((g[:,k],r[:,k]))
            theta=evolve(history,'meta',base,theta,prior,logit.sigmoid(),.8)
        return objective(g[:,8],r[:,8],v[:,8],theta).mean()
    grad=torch.autograd.grad(risk(rate),rate)[0].item()
    fd=((risk(rate.detach()+1e-5)-risk(rate.detach()-1e-5))/2e-5).item()
    assert abs(grad)>1e-8 and abs(fd-grad)<1e-6*abs(grad)
    return dict(full_eight_update_gradient=grad,finite_difference=fd)

def lock():
    save(RESULTS/'meta-gradient.json',meta_gradient())
    names=['common.py','audit.py','baseline.py','online.py','unroll.py','registry.py','score.py',
           'freeze.py','PROTOCOL.md','HYPOTHESES.md','protocol/references.json','results/meta-gradient.json','results/audit.json','results/upstream.json']
    files=[HERE/n for n in names]+list((RESULTS/'baseline').rglob('fit.json'))
    files+=list((RESULTS/'baselines').glob('*.json'))
    files += [PARENT/n for n in ['results/outer-lock.json','eval_protocol/freeze.json','eval_protocol/episodes.json',
              'eval_protocol/engine.py','eval_protocol/search.py','session.py','models.py','release/outer.py']]
    files += [ROOT/n for n in ['reliability/checkpoints/current.pt','reliability/networks.py','reliability/backbone.py','research/structured_residual/core.py']]
    save(HERE/'protocol/freeze.json',{str(p.relative_to(ROOT)):digest(p) for p in sorted(files)})
if __name__=='__main__':lock()
