"""Synthetic mechanism tests keep the user's scientific epsilon independent of test fixtures."""
import torch
from .sampler import refine

class Unit:
    def __init__(self,z,mode):
        self.target=torch.zeros_like(z)
        self.mode=mode

    def read(self,z):
        if self.mode=='constant':
            h=z*0+1
        elif self.mode=='almost_flat':
            h=1+z*1e-10
        else:h=z
        # Future readout deliberately worsens as a positive z approaches zero.
        return h,2-z

def exercise(vals,eps,step=1.,limit=10,backs=4,mode='linear'):
    z=torch.tensor(vals).float().reshape(-1,1,1,1,1)
    level=Unit(z,mode)
    issued={};trace=[]
    def emit(idx,clean,past):
        for k,i in enumerate(idx.tolist()):
            assert i not in issued
            issued[i]=(float(clean[k]),float(past[k]))
    def record(event,mask,loss,updates,alpha):
        for i in mask.nonzero(as_tuple=True)[0].tolist():trace.append((i,event,float(loss[i])))
    rows=refine(level,z,eps,step,limit,backs,emit,record)
    assert set(issued)==set(range(len(z)))
    return rows,issued,trace

def test_first_crossing_and_independent_draws():
    rows,issued,trace=exercise([.5,1.5,2.5],.25)
    assert [r['updates'] for r in rows]==[0,1,2]
    assert all(r['reached'] for r in rows)
    assert all(issued[i]==(1.5,.5) for i in range(3))
    for i in range(3):
        losses=[v for k,e,v in trace if k==i and e in ('initial','accept')]
        assert all(v>.25 for v in losses[:-1]) and losses[-1]<=.25

def test_backtracking_and_failure_paths():
    rows,_,trace=exercise([1.],0.,step=4.)
    assert [e for _,e,_ in trace]==['initial','reject','reject','accept']
    assert rows[0]['updates']==1 and rows[0]['trials']==3
    rows,_,_=exercise([2.5],0.,limit=1)
    assert rows[0]['status']=='update_budget' and not rows[0]['reached']
    rows,_,_=exercise([1.],0.,mode='constant')
    assert rows[0]['status']=='zero_gradient'
    rows,_,_=exercise([0.],0.,mode='almost_flat')
    assert rows[0]['status']=='line_search_stalled' and rows[0]['updates']==0

def test_stop_at_entry_with_no_budget():
    rows,_,_=exercise([.5,1.],.25,limit=0)
    assert [r['status'] for r in rows]==['reached','update_budget']
