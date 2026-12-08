"""Synthetic mechanism tests keep the user's scientific epsilon independent of test fixtures."""
import torch
from .sampler import refine,refine_thresholds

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

def test_multiple_thresholds_publish_independently_on_first_crossing():
    values=[.5,1.5,2.5,8.]
    z=torch.tensor(values).reshape(-1,1,1,1,1)
    cutoffs=(.25,2.25,6.25)
    outputs={e:{} for e in cutoffs}
    events={e:[] for e in cutoffs}
    def emit(e,idx,clean,past):
        for i,c,h in zip(idx.tolist(),clean.flatten().tolist(),past.flatten().tolist()):
            assert i not in outputs[e]
            outputs[e][i]=(c,h)
    def record(e,event,mask,loss,updates,alpha):
        for i in mask.nonzero(as_tuple=True)[0].tolist():
            events[e].append((i,event,float(loss[i])))
    rows=refine_thresholds(Unit(z,'linear'),z,cutoffs,1.,3,4,emit,record)
    for e in cutoffs:
        solo,fields,trace=exercise(values,e,limit=3)
        assert outputs[e]==fields and events[e]==trace
        for a,b in zip(solo,rows[e]):
            assert {k:v for k,v in a.items() if k!='refine_seconds'}=={
                k:v for k,v in b.items() if k!='refine_seconds'}

def test_memory_exhaustion_keeps_last_accepted_readout():
    # Reads 4 and 5 are respectively the second gradient and the second trial.
    for fail_at in (4,5):
        z=torch.tensor([.5,2.5]).reshape(-1,1,1,1,1)
        class Limited(Unit):
            calls=0
            def read(self,z):
                self.calls+=1
                if self.calls==fail_at:
                    raise torch.cuda.OutOfMemoryError('simulated allocation failure')
                return super().read(z)
        issued={}
        events=[]
        def record(indices,clean,past):
            for i,c,h in zip(indices.tolist(),clean.flatten().tolist(),past.flatten().tolist()):
                assert i not in issued
                issued[i]=(c,h)
        def trace(event,mask,loss,updates,alpha):
            events.append((event,mask.nonzero(as_tuple=True)[0].tolist()))
        rows=refine(Limited(z,'linear'),z,.25,1.,10,2,record,trace)
        assert [r['status'] for r in rows]==['reached','resource_exhausted']
        assert rows[1]['updates']==1 and rows[1]['stop_history_mse']==2.25
        assert issued=={0:(1.5,.5),1:(.5,1.5)}
        assert events[-1]==('resource_exhausted',[1])
