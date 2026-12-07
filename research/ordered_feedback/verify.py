import copy
import torch
import pandas as pd
from .register import RESULT,read,save
from .stream import Stream
from .base import Bases
from .measure import dataset
from .train import load_head
from .tape import tape
from research.long_residual_innovation.predict import Forecast

def rejected(fn):
    try:fn()
    except (RuntimeError,ValueError):return True
    return False

@torch.no_grad()
def main():
    d,rows=dataset('selection');uv=d[:1].cuda()
    base=Bases();x=uv[:,:,:20].contiguous()
    a=Stream(base,'mean318','A',x)
    independent=Forecast('mean318',42)(x,180)
    p=torch.cat([a.issue() for _ in range(9)],2)
    diff=float((p-independent).abs().max())
    torch.testing.assert_close(p,independent,atol=1e-6,rtol=1e-6)
    b=Stream(base,'mean318','B',x);b_first=b.issue()
    assert rejected(lambda:a.reveal(x)) and rejected(a.issue) and rejected(b.issue)
    assert rejected(lambda:b.reveal(x[:,:,:1]))
    published=b_first.clone();b_first.fill_(0)
    torch.testing.assert_close(b.pending,published)
    b.reveal(uv[:,:,20:40])
    assert rejected(lambda:b.reveal(x))
    assert not torch.equal(b.h,x)
    torch.testing.assert_close(b.h,uv[:,:,20:40])
    torch.testing.assert_close(p[:,:,:20],published)
    class Inspect:
        def __init__(self):self.calls=[]
        def __call__(self,h,b,j,feedback,issued,prev_history,state):
            self.calls.append((h.clone(),None if feedback is None else feedback.clone()))
            return torch.full_like(b,.003),(h[:,0,0].clone(),)
    aw,bw=Inspect(),Inspect()
    sa,sb=Stream(base,'simple','A',x,aw),Stream(base,'simple','B',x,bw)
    pa,pb=sa.issue(),sb.issue()
    y=uv[:,:,20:40]
    sb.reveal(y)
    sa.issue();sb.issue()
    assert aw.calls[0][1] is bw.calls[0][1] is aw.calls[1][1] is None
    torch.testing.assert_close(aw.calls[1][0],pa,atol=0,rtol=0)
    torch.testing.assert_close(bw.calls[1][0],y,atol=0,rtol=0)
    torch.testing.assert_close(bw.calls[1][1],y-pb,atol=0,rtol=0)
    m=read(RESULT/'reference.json')['B']
    fields=tape(base,'selection','B',m,d,rows)[:1].cuda()
    s=Stream(base,m,'B',x,load_head('B','ordered',42))
    deltas=[]
    for j in range(9):
        s.issue()
        deltas.append(float((s.last_base-fields[:,j]).abs().max()))
        torch.testing.assert_close(s.last_base,fields[:,j],atol=2e-5,rtol=1e-5)
        s.reveal(uv[:,:,20+20*j:40+20*j])
    save(RESULT/'interface-audit.json',dict(mean318_replay_max=diff,b_reference_live_vs_tape_by_block=deltas,
        first20_A_B_max=float((p[:,:,:20]-published).abs().max()),self_feedback=True,actual_published_error_checked=True,
        rejects_blind_reveal=True,rejects_partial_double_and_early_issue=True,publication_copy=True))
if __name__=='__main__':main()
