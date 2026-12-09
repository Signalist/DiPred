"""Actual A feedback, deployment/training parity and immutable complete issues on real data."""
import torch
from .core import Endpoints,OUT,cases,dump,step
from .deploy import Forecast
from .diagnostics import load

@torch.no_grad()
def main():
    ep=Endpoints()
    uv,rows=cases('selection')
    x=uv[:2,:,:20].cuda()
    m,spec=load('A-corr-direct-full-s42-n144-h2-allfit')
    a=Forecast(x,'A','corr',m,ep);h=x;r=torch.zeros_like(h);maxima=[]
    for j in range(9):
        target,b,_=step(ep,m,'corr',x,h,r,j)
        actual=a.issue()
        maxima.append(float((actual-target).abs().max()))
        assert torch.equal(a.h,actual) and torch.equal(a.r,actual-a.b)
        h=target;r=h-b
        actual.add_(10.)  # External scorer/consumer cannot mutate outstanding history.
    assert max(maxima)<1.e-6
    try:a.reveal(uv[:2,:,20:40])
    except RuntimeError:pass
    else:raise AssertionError('A accepted a mid-forecast measurement')
    try:a.issue()
    except RuntimeError:pass
    else:raise AssertionError('A issued beyond 180')
    dump(OUT/'live-A.json',dict(source_files=[r['file'] for r in rows[:2]],start=[r['start'] for r in rows[:2]],
            window_max_abs=maxima,actions_equal_actual_minus_native=True,consumer_mutation_isolated=True,
            midstream_reveal_and_tenth_issue_rejected=True))
if __name__=='__main__':main()
