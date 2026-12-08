"""The deployed public interface consumes physical H20 blocks and mature observations."""
import numpy as np
import torch
from research.protocol180.session import Session
from .registry import *
from .deploy_lock import verify

class Predictor:
    def __init__(self,task,seed=42,arm=None):
        if task not in ('A','B') or seed not in SEEDS:raise ValueError('Unknown task or seed')
        verify();setup(seed)
        lock=load(HERE/'protocol/deploy.json')[task]
        self.arm=arm or lock['primary']
        row=lock['arms'][self.arm];ck=None
        if row.get('checkpoints'):
            ck=HERE/row['checkpoints'][str(seed)]['path']
            if digest(ck)!=row['checkpoints'][str(seed)]['sha']:raise ValueError('Incorrect learned weights')
        if row['spec']['family']=='separate':
            from .separate import PhysicalHeads,PhysicalSession
            self.session=PhysicalSession(task,Native(),PhysicalHeads(seed,row['spec'],ck))
        else:
            obj,route=build(task,row['spec'],seed,ck)
            self.session=Session(task,Native(),obj,route)
    def reset(self,initial,dt,first_time=0.):
        if not np.isfinite(first_time):raise ValueError('Finite first time required')
        h=torch.as_tensor(initial,dtype=torch.float32,device='cuda')
        self.session.reset(h,dt,first_time)
    def predict_block(self):
        return tuple(host(v).copy() for v in self.session.predict_block())
    def reveal(self,observed,*,last_frame,observed_through):
        self.session.reveal(torch.as_tensor(observed,dtype=torch.float32,device='cuda'),
                            last_frame=last_frame,observed_through=observed_through)
