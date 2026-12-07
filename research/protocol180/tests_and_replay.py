"""Verify clock integrity for trained adapters, exact physical archive provenance and reset."""
import json
import numpy as np
import torch
from .eval_protocol.engine import Observations,episodes,Native,host
from .session import Session
from .train import restore
from .paths import *

def check_model(task,cfg,seed,ck):
    row=episodes('dev')[0];obs=Observations(row);dt=row['dt']
    net=restore(task,cfg,seed,ck);native=Native();s=Session(task,native,net,cfg['writeback'])
    labels=[obs.label(k) for k in range(9)]
    before=sha(b''.join(host(t).tobytes() for t in native.state_dict().values()))
    def replay(change):
        s.reset(obs.h,dt)
        result=[]
        for k in range(9):
            _,z=s.predict_block()
            result.append(z)
            if task=='B':
                v=labels[k]+(.01 if change and k==2 else 0)
                s.reveal(v,last_frame=40+20*k,observed_through=(39+20*k)*dt)
        return [sha(host(v).tobytes()) for v in result]
    original=replay(False);modified=replay(True);reset=replay(False)
    assert original==reset and original[:3]==modified[:3]
    if task=='A':assert original==modified
    else:assert original[3]!=modified[3]
    after=sha(b''.join(host(t).tobytes() for t in native.state_dict().values()))
    assert before==after
    return dict(task=task,seed=seed,native_state=after,reset_equal=True,prefix_equal=True,
                after_third_reveal_changed=(original[3]!=modified[3]),calls=native.calls)
