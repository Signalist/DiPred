import numpy as np
import pytest
import torch
from .common import best,issue_moments,reveal_moments,loss
from .controller import Control,History

def test_field_loss_and_convex_minimum():
    gen=torch.Generator().manual_seed(20)
    p=torch.randn(3,2,20,3,4,generator=gen);y=torch.randn(1,2,20,3,4,generator=gen)
    delta,q=issue_moments(p);a,b=reveal_moments(p,delta,y)
    w=best(a,q)
    assert (w>=0).all() and w.sum()<=1
    mixed=p[0].double()+torch.einsum("i,ichxy->chxy",torch.tensor(w),delta)
    np.testing.assert_allclose(loss(b,a,q,w),float((y-mixed).square().mean()))
    assert all(loss(b,a,q,w)<=loss(b,a,q,np.array([i,j])/20)+1e-12
               for i in range(21) for j in range(21-i))
    assert np.allclose(q,issue_moments(p)[1]) and not np.allclose(a,reveal_moments(p,delta,y+10)[0])

def test_mature_only_and_reset():
    lock=dict(unit=1.,eta=.2,discount=1.,scale=1.,fixed=[.3,.3],stack_ridge=1.,models={})
    a,b=[Control(lock) for _ in range(2)]
    q=np.eye(2);h=np.zeros(12)
    wa=a.issue(h,q);wb=b.issue(h,q)
    with pytest.raises(RuntimeError):a.issue(h,q)
    saved=wa["boa"].copy()
    a.reveal(np.array([4.,-1.]));b.reveal(np.array([-1.,4.]))
    np.testing.assert_equal(wa["boa"],saved)
    np.testing.assert_equal(wa["boa"],wb["boa"])
    assert not np.allclose(a.issue(h,q)["boa"],b.issue(h,q)["boa"])
    np.testing.assert_equal(Control(lock).issue(h,q)["boa"],saved)
    with pytest.raises(RuntimeError):History(1).reveal(np.zeros(2))
