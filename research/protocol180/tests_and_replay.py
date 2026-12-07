"""Verify clock integrity for trained adapters, exact physical archive provenance and reset."""
import json
import numpy as np
import torch
from .eval_protocol.engine import Observations,episodes,Native,host
from .session import Session
from .release.outer import sealed_model
from .paths import *

def check_model(task,cfg,seed,ck):
    row=episodes('dev')[0];obs=Observations(row);dt=row['dt']
    net=sealed_model(task,cfg,seed,ck);native=Native();s=Session(task,native,net,cfg['writeback'])
    labels=[obs.label(k) for k in range(9)]
    before=sha(b''.join(host(t).tobytes() for t in native.state_dict().values()))
    def parameters():
        if hasattr(net,'net'):
            arrays=[v for v in net.net.parameters()]
        elif hasattr(net,'weights'):
            arrays=[net.local if net.local is not None else net.weights]
        else:
            arrays=[]
        return sha(b''.join(host(v).tobytes() for v in arrays))
    counts=[];starts=[]
    def replay(change):
        s.reset(obs.h,dt)
        initial=parameters();starts.append(initial)
        assert s.pending is None and s.R is None and s.E is None and not s.mature
        result=[];param_changes=0
        for k in range(9):
            prior=parameters()
            _,z=s.predict_block()
            result.append(z)
            assert parameters()==prior
            if task=='B':
                v=labels[k]+(.01 if change and k==2 else 0)
                s.reveal(v,last_frame=40+20*k,observed_through=(39+20*k)*dt)
            moved=parameters()!=prior
            if k==8 or task=='A':assert not moved
            param_changes+=int(moved)
        counts.append(param_changes)
        return [sha(host(v).tobytes()) for v in result]
    original=replay(False);modified=replay(True);reset=replay(False)
    assert original==reset and original[:3]==modified[:3]
    if task=='A':assert original==modified
    else:assert original[3]!=modified[3]
    after=sha(b''.join(host(t).tobytes() for t in native.state_dict().values()))
    assert before==after and len(set(starts))==1
    assert counts==[8 if cfg.get('adapt') or cfg.get('lr_online') else 0]*3
    return dict(task=task,seed=seed,native_state=after,reset_equal=True,prefix_equal=True,
                after_third_reveal_changed=(original[3]!=modified[3]),calls=native.calls,changed_parameter_updates=counts[0],initial_parameter_hash=starts[0])
