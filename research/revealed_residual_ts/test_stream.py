"""Run against the selected weights and actual source windows."""
import pytest
import torch
from .data import OUT,configure,json,records,tape
from .model import coefficients,noises,selected
from .stream import Stream

@pytest.fixture(scope='module')
def sample_data():
    configure()
    return tape('selection',records('selection')[0])

def test_publish_before_truth_and_reset(sample_data):
    z=sample_data;w=z['w'][:5].cuda()
    def fresh(kind):return Stream(w[:1],'causal-test',kind,42,online=(.0003,1,2))
    for kind in ('direct','ts'):
        first=fresh(kind)
        assert first.previous is None and not first.replay and not first.optimizer.state
        with pytest.raises(RuntimeError):first.reveal(w[1:2])
        with pytest.raises(ValueError):Stream(w[:1,:,:19],'bad',kind)
        def prefix(stream,future):
            frozen={name:value.detach().clone() for name,value in stream.model.named_parameters()
                    if not value.requires_grad}
            assert all(not value.requires_grad for value in stream.native.parameters())
            issues=[];initial=[p.detach().clone() for p in stream.model.net.future.parameters()]
            for j in range(3):
                h=w[j:j+1]
                issued=stream.predict()
                saved=stream.pending.raw.clone();issued.raw.add_(7.)
                assert torch.equal(saved,stream.pending.raw)
                with pytest.raises(RuntimeError):stream.predict()
                with pytest.raises(ValueError):stream.reveal(w[j+1:j+2,:,:19])
                y=w[j+1:j+2] if j<2 else future
                d=issued.correction.clone();corrected=issued.issued.clone()
                r,e=stream.reveal(y)
                torch.testing.assert_close(r,y-saved,atol=0,rtol=0)
                torch.testing.assert_close(r,d+e,rtol=3e-5,atol=8e-8)
                torch.testing.assert_close(y,saved+d+e,rtol=1e-5,atol=8e-8)
                assert torch.equal(saved,stream.previous) and torch.equal(stream.h,y)
                if j==0:
                    assert not d.any() and not stream.replay and not stream.optimizer.state
                else:
                    hist,prev,raw,label=stream.replay[-1]
                    assert torch.equal(hist,h) and torch.equal(prev,issues[-1][0])
                    assert torch.equal(raw,saved) and torch.equal(label,y)
                issues.append((saved,d,corrected))
            assert stream.optimizer.state
            assert all(torch.equal(v,frozen[name]) for name,v in stream.model.named_parameters() if name in frozen)
            assert any(not torch.equal(a,b) for a,b in zip(initial,stream.model.net.future.parameters()))
            return issues
        a=prefix(first,w[3:4])
        other=fresh(kind)
        assert other.number==0 and other.pending is None and other.previous is None and not other.optimizer.state
        b=prefix(other,-w[3:4]+.123)
        for one,two in zip(a,b):
            for x,y in zip(one,two):torch.testing.assert_close(x,y,atol=0,rtol=0)
        assert first.number==3 and len(first.replay)==2

def test_noise_mask_and_no_clean_history_bypass(sample_data):
    h=sample_data['w'][1:2].cuda();prev=sample_data['b'][:1].cuda();b=sample_data['b'][1:2].cuda()
    model=selected('ts',42);k=model.input(h,prev);nh,nf=noises(h.shape,219)
    levels=[]
    def inspect(i,s,known,variable,t,history,future,grad):
        signal,sigma=coefficients(t)
        torch.testing.assert_close(known,signal*k+sigma*nh)
        if i==0:torch.testing.assert_close(variable,nf,atol=0,rtol=0)
        # Identical visible noisy state can be constructed from a different clean past.
        # The network cannot tell the decompositions apart via an extra raw-history input.
        shifted=k+.2
        altered_noise=nh-.2*signal/sigma
        # On elements where the two float32 decompositions round identically,
        # change the clean past and noise together. Keep the other elements intact.
        match=(signal*shifted+sigma*altered_noise)==known
        assert match.float().mean()>.1
        equivalent=signal*torch.where(match,shifted,k)+sigma*torch.where(match,altered_noise,nh)
        torch.testing.assert_close(equivalent,known,atol=0,rtol=0)
        alt=model.net(equivalent,variable,model.conditions(h,b),t)
        torch.testing.assert_close(alt[0],history,atol=0,rtol=0)
        torch.testing.assert_close(alt[1],future,atol=0,rtol=0)
        levels.append((float(grad.abs().max()),float((history-k).abs().max())))
    model.draw(h,prev,b,(nh,nf),4,0,inspect=inspect)
    assert len(levels)==4 and max(g for g,_ in levels)>0 and min(v for _,v in levels)>0

def test_raw_refresh_uses_actual_observation(sample_data):
    w=sample_data['w'][:4].cuda();raw=sample_data['b'][:3]
    f=Stream(w[:1],'refresh','b1')
    for i in range(3):
        p=f.predict()
        torch.testing.assert_close(p.raw.cpu(),raw[i:i+1],atol=0,rtol=0)
        f.reveal(w[i+1:i+2])
