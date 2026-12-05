import pytest
import torch
from .core import Encoder,solve,gram
from .stream import NeuralStream,add_field

def test_solver_matches_augmented_reference():
    torch.manual_seed(152)
    x=torch.randn(19,4,dtype=torch.double);y=torch.randn(19,3,dtype=torch.double)
    w0=torch.randn(4,3,dtype=torch.double);lam=.17
    matrix=torch.cat([x,(len(x)*lam)**.5*torch.eye(4,dtype=x.dtype)])
    target=torch.cat([y,(len(x)*lam)**.5*w0])
    ref=torch.linalg.lstsq(matrix,target).solution
    torch.testing.assert_close(solve(*gram(x,y),w0,lam),ref)

def test_query_gradient_through_support_encoder():
    torch.manual_seed(114)
    net=Encoder().double()
    x=torch.randn(2,2048,84,dtype=torch.double)
    y=torch.randn(2,2048,40,dtype=torch.double)
    support=net(x[:1])[0];query=net(x[1:])[0].detach()
    head=solve(*gram(support,y[0]),net.w0.detach(),.1)
    loss=(query@head-y[1]).square().mean()
    loss.backward()
    assert all(torch.isfinite(p.grad).all() and p.grad.norm()>1e-10
               for p in [net.mix.weight,net.local.weight])

def test_reveal_and_reset():
    torch.manual_seed(29)
    net=Encoder()
    x=torch.randn(2048,84);p=torch.randn(1,2,20,32,64)
    y=torch.randn(2048,40,dtype=torch.double)
    a,b=[NeuralStream(net,.01,"C") for _ in range(2)]
    for state in (a,b):
        assert torch.equal(state.issue(None,p)["C"],p)
        with pytest.raises(RuntimeError):state.issue(None,p)
        state.reveal(y)
    pa=a.issue(x,p)["C"];pb=b.issue(x,p)["C"];saved=pa.clone()
    a.reveal(y);b.reveal(y+2)
    assert torch.equal(saved,pa) and torch.equal(pa,pb)
    assert not torch.equal(a.issue(x,p)["C"],b.issue(x,p)["C"])
    new=NeuralStream(net,.01,"C")
    assert new.hist==[] and not new.pending
    assert torch.equal(new.issue(x,p)["C"],p)
    assert torch.equal(add_field(p,torch.zeros_like(y)),p)
