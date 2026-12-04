import torch
from .common import indices,fit,improve,meta_moments,scale_step

def test_legal_age_counts():
    for n in range(30):
        a=[indices(k,n) for k in ("recent","delayed4","delayed8","spread")]
        if n<12:
            assert a==[[],[],[],[]]
        else:
            assert all(len(set(v))==4 and min(v)>=0 and max(v)<n for v in a)
            assert [i-4 for i in a[0]]==a[1] and [i-8 for i in a[0]]==a[2]
        if n>=13:
            for k in [3,4,7,13]:
                ix=indices("span"+str(k),n)
                assert len(ix)==k and max(ix)-min(ix)==12 and sum(n-i for i in ix)==7*k
        assert indices("prefix4_frozen",n)==(list(range(4)) if n>=4 else [])

def test_same_support_and_meta_loss():
    gen=torch.Generator().manual_seed(180)
    data=torch.randn(14,40,124,generator=gen,dtype=torch.float64)
    g=data.transpose(1,2)@data/40
    ix=indices("delayed8",13)
    w=fit(g[ix].mean(0),1)[None]
    g[12]*=100
    torch.testing.assert_close(w,fit(g[list(reversed(ix))].mean(0),1)[None])
    alpha=torch.randn(2,4,generator=gen,dtype=g.dtype)
    G,c=meta_moments(w,g[-1:])
    predicted=(2*c*alpha-(G@alpha.unsqueeze(-1)).squeeze(-1)*alpha).sum((1,2))
    torch.testing.assert_close(predicted,improve(g[-1:],scale_step(w,alpha)))

def test_published_issue_survives_reveal_and_resets():
    from .stream import Stream
    g=torch.Generator().manual_seed(41)
    shape=(1,2,20,32,64)
    h,b,p,y=[torch.randn(shape,generator=g) for _ in range(4)]
    m=dict(w=torch.randn(84,40,generator=g,dtype=torch.float64)*.001,
           spatial=torch.zeros(2048),scale=torch.ones(84,dtype=torch.float64))
    lock=dict(ridge=1.,meta_arm="prefix_all",alpha={})
    a=Stream(m,lock,confirm=True)
    c=Stream(m,lock,confirm=True)
    for state in (a,c):
        assert torch.equal(state.issue(h,b,p)["recent"],p)
        state.reveal(y)
    pa=a.issue(h,b,p)["prefix_all"]
    pc=c.issue(h,b,p)["prefix_all"]
    saved=pa.clone()
    assert torch.equal(pa,pc)
    a.reveal(y);c.reveal(y+.01)
    assert torch.equal(saved,pa)
    assert not torch.equal(a.issue(h,b,p)["prefix_all"],c.issue(h,b,p)["prefix_all"])
    assert torch.equal(Stream(m,lock,confirm=True).issue(h,b,p)["prefix_all"],p)
