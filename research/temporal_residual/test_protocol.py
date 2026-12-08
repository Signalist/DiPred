import numpy as np
import pytest
import torch
from . import evaluation as ev
from .data import Native,records
from .deploy import Predictor
from .spectral import transform
from .conditional import invert


@pytest.mark.parametrize("protocol",["unobserved","lttta"])
def test_evaluation_information_boundary(monkeypatch,tmp_path,protocol):
    events=[]
    def obs(ids,j):
        events.append(("read",j))
        return torch.full((1,2,20,32,64),float(j))
    class Fake:
        def __init__(self,*args): pass
        def issue(self,h):
            events.append(("issue",float(h[0,0,0,0,0])))
            return h+10,h+9
    def score(p,y):
        events.append(("score",float(y[0,0,0,0,0])))
        return np.zeros((1,2,20,5))
    monkeypatch.setattr(ev,"Forecast",Fake)
    monkeypatch.setattr(ev,"Native",lambda:None)
    monkeypatch.setattr(ev,"load_block",obs)
    monkeypatch.setattr(ev,"OUT",tmp_path)
    monkeypatch.setattr(ev,"metrics",score)
    monkeypatch.setattr(ev,"origins",lambda role:[dict(file="one",start=0)])
    ev.long("validation",["simple"],[42],[protocol])
    expected=[("read",0)]
    if protocol=="unobserved":
        expected += [("issue",10*j) for j in range(9)]
        for j in range(1,10): expected += [("read",j),("score",j)]
    else:
        for j in range(9): expected += [("issue",j),("read",j+1),("score",j+1)]
    assert events==expected


def test_phase_representation_and_frozen_predictor():
    x=torch.randn(2,2,20,32,64,device="cuda")
    torch.testing.assert_close(invert(transform(x),x),x,atol=2e-6,rtol=1e-6)
    assert all(not p.requires_grad for p in Native().parameters())
    groups=records()
    hashes=[r["sha256_first200"] for rows in groups.values() for r in rows]
    assert len(hashes)==len(set(hashes))


def test_stream_cannot_reveal_before_issue_or_issue_twice():
    h=torch.randn(1,2,20,32,64,device="cuda")*.005
    stream=Predictor("lttta",method="episode_current")
    stream.reset(h)
    with pytest.raises(RuntimeError): stream.score_and_reveal(h)
    y=stream.issue()
    with pytest.raises(RuntimeError): stream.issue()
    m=stream.score_and_reveal(h)
    torch.testing.assert_close(m,(y.double()-h.double()).square().mean((-1,-2)))
    full=Predictor("unobserved",method="episode_current")
    with pytest.raises(RuntimeError): full.score_and_reveal(h)
    torch.testing.assert_close(full(h)[:,:,:20],y)


def test_deployable_conditioning_uses_own_window_only():
    h=torch.randn(2,2,20,32,64,device="cuda")*.02
    b=h*.9
    for name in ("conditioned","tile16_phase"):
        model=ev.Forecast(name,42,None)
        a=model.issue(h,b)[0]
        # Hold batch shape fixed while replacing all other trajectory values.
        other=h.clone();other[1]*=4
        changed=model.issue(other,other*.9)[0]
        torch.testing.assert_close(a[0],changed[0],atol=0,rtol=0)
    with pytest.raises(ValueError): ev.Forecast("conditioned_swap",42,None)
