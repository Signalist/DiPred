"""Chronology regressions using real validation fields and the locked DiPred readout."""
import torch
from .adapt import Stream, setup as load_model
from .source import configure, package

def test_reveal_timing_and_reset():
    configure()
    with torch.inference_mode():
        m=load_model("dipred")
        _,h,b,p,y=next(package("dipred","val"))
        cfg={"adapt":("amp",.1),"fixed":("fixed",0)}
        a,c=Stream(m,cfg),Stream(m,cfg)
        for j in range(3):
            issued=a.issue(h[j:j+1],b[j:j+1],p[j:j+1])
            other=c.issue(h[j:j+1],b[j:j+1],p[j:j+1])
            if j<2:
                for k in cfg:assert torch.equal(issued[k],other[k])
            else:
                assert not torch.equal(issued["adapt"],other["adapt"])
            if j==0:assert torch.equal(issued["adapt"],p[:1])
            archived=issued["adapt"].clone()
            a.reveal(y[j:j+1])
            c.reveal(y[j:j+1]+(.01 if j==1 else 0))
            assert torch.equal(issued["adapt"],archived)
        reset=Stream(m,cfg)
        assert not reset.weights and reset.prev_error is None
        assert torch.equal(reset.issue(h[:1],b[:1],p[:1])["adapt"],p[:1])
