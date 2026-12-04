"""Counterfactual future-label, cold start, replay and independent reset tests."""
import inspect
import torch
from research.structured_residual.core import Native
from .data import OUT,CFG,rows,load,setup,DEVICE,save_json,read_json
from .stream import Stream,state_hash


def run():
    row=rows("selection")[0]
    x,b=[v[:8].to(DEVICE) for v in load(row)]
    native=Native(device=DEVICE)
    torch.testing.assert_close(native(x),b,rtol=0,atol=0)
    assert set(inspect.signature(Stream.predict).parameters)=={"self","h","b"}
    rdata=read_json(OUT/"selection-cache.json")["native"]
    verified={}
    for arm in ("Simple-M0","Simple-M1","DY-M0","DY-M1","IF-single-M1"):
        s=Stream(arm,42,1,.0001)
        torch.testing.assert_close(s.net.mu.flatten(),native.mean.flatten(),rtol=0,atol=0)
        torch.testing.assert_close(s.net.sd.flatten(),native.std.flatten(),rtol=0,atol=0)
        assert native.provenance()["checkpoint_sha256"]==rdata["checkpoint_sha256"]
        initial=state_hash(s.net)
        def play(replace):
            s.reset()
            assert s.mem is s.pending is s.replay is None and s.k==s.updates==0 and not s.opt.state and state_hash(s.net)==initial
            states=[];out=[]
            for k in range(3):
                h=x[k:k+1] if k!=2 or not replace else x[k:k+1]+.007
                base=native(h) if replace and k==2 else b[k:k+1]
                states.append(state_hash(s.net));delta,issued=s.predict(h,base)
                stored=issued.detach().clone()
                args=s.pending
                if k==0:
                    assert not any(v.count_nonzero() for v in args[2:])
                else:
                    assert args[-1].item()==1 and torch.equal(args[4],prev_r)
                try:
                    s.predict(h,base)
                except RuntimeError:
                    pass
                else:
                    raise AssertionError("issued twice")
                y=x[k+1:k+2]+(.007 if replace and k==1 else 0)
                s.reveal(y)
                assert s.replay[0] is args and torch.equal(s.replay[1],y-base)
                assert torch.equal(stored,issued) and torch.equal(s.mem[2],y-base)
                assert s.updates==k+1 and s.mem[-1]==k
                prev_r=s.mem[2]
                out.append(stored)
            return states,out
        states,issued=play(False)
        changed,other=play(True)
        assert states[:2]==changed[:2] and states[2]!=changed[2]
        assert all(torch.equal(issued[j],other[j]) for j in (0,1))
        assert not torch.equal(issued[2],other[2])
        verified[arm]="modified second unrevealed label; pre-issue weights and outputs identical through second issue; next changed"
    save_json(OUT/"causality.json",dict(tests=verified,normalization="exact equality to frozen checkpoint",cold_valid=0,
                    reset="weights, optimizer, pending, replay, memory, counters",predict_arguments=["h","b"]))
    print("All five deployed architectures passed future-label, replay, reset and normalization tests.")


if __name__=="__main__":
    setup();run()
