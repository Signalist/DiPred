"""Zero start, learning gradients, physical point issuance and synchronized latency."""
import json
import time
import numpy as np
import pandas as pd
from mean_model import HERE,restore,LocationShape,torch
from budget_issue import BudgetIssue
from issue import Issue
from fit_state import device, load_split
from common import load
from law import Law
from transport import draw

from issue_mean import DirectIssue

def main():
    device()
    law=Law('separable')
    data=load('fit')
    z,e=data['z'][[0,-1]].cuda(),data['e'][[0,-1]].cuda()
    s=law.scale(z).detach()
    checks=[]
    for arm in ('physical','standard','joint','endpoint_fm_std'):
        torch.manual_seed(42)
        m=LocationShape(arm).cuda()
        q=m.location(z,s)
        assert not q.abs().any()
        opt=torch.optim.AdamW(m.parameters(),lr=.001)
        losses=[];grads=[]
        for _ in range(100):
            y=m.location(z,s)
            denom=s if arm in ('standard','endpoint_fm_std') else .02
            loss=((y-e)/denom).square().mean()
            opt.zero_grad(set_to_none=True);loss.backward()
            grads.append(float(m.condition[0].weight.grad.norm()))
            opt.step();losses.append(float(loss.detach()))
        assert grads[1]>0 and losses[-1]<losses[0]
        checks.append(dict(arm=arm,initial_physical=float(q.abs().max()),first_grad=grads[0],next_grad=grads[1],
                        start=losses[0],finish=losses[-1]))
    x=load_split('source_selection')['x'][:1].cuda()
    old=BudgetIssue(42);base=Issue('strong')
    new=DirectIssue('standard',42,'selected')
    calls={'v':lambda:base.predict(x),'direct_precision':lambda:new.predict(x),
           'wide_paired8':lambda:old.predict_antithetic(x,42,8),'wide_paired32':lambda:old.predict_antithetic(x,42,32)}
    if (HERE/'standard_noscale_42_2250.pt').exists():
        no_scale=DirectIssue('standard_noscale',42,2250)
        calls['direct_precision_no_scale']=lambda:no_scale.predict(x)
        with torch.no_grad():
            v,z=no_scale._prepare(x)
            assert torch.equal(no_scale.loc.location(z,torch.zeros_like(v)),no_scale.loc.location(z,torch.ones_like(v)))
    rows=[]
    rng=np.random.default_rng(901)
    for rep in range(-4,32):
        for name in rng.permutation(list(calls)):
            torch.cuda.synchronize();start=time.perf_counter()
            result=calls[name]()
            torch.cuda.synchronize()
            if rep>=0:rows.append(dict(rep=rep,arm=name,ms=1000*(time.perf_counter()-start)))
            assert result.shape==x.shape and torch.isfinite(result).all()
    pd.DataFrame(rows).to_csv(HERE/'timing.csv',index=False)
    (HERE/'checks.json').write_text(json.dumps(checks,indent=2)+'\n')
if __name__=='__main__':main()
