"""Public physical deployment and state inspection. Each stream owns one instance."""
from .models import *
class Predictor:
    def __init__(self,task,seed=42,arm=None):
        if task not in ('A','B') or seed not in SEEDS:raise ValueError('invalid task or seed')
        setup(seed);lock=load(HERE/'protocol/seal.json')
        for name,tag in lock['source'].items():
            if digest(ROOT/name)!=tag:raise ValueError('changed sealed source '+name)
        self.arm=arm or lock['primary'][task]
        if self.arm not in lock['arms'][task]:raise ValueError('arm outside seal')
        ck=checkpoint(task,self.arm,seed)
        if ck is not None:assert digest(ck)==lock['weights'][task][self.arm][str(seed)]
        self.session=Session(task,Native(),build(task,self.arm,seed,ck),task=='B')
    def reset(self,h,dt,first_time=0.):
        if not np.isfinite(first_time):raise ValueError('finite time required')
        self.session.reset(torch.as_tensor(h,device='cuda',dtype=torch.float32),dt,first_time)
    def predict_block(self):
        return tuple(host(x).copy() for x in self.session.predict_block())
    def reveal(self,y,*,last_frame,observed_through):
        self.session.reveal(torch.as_tensor(y,device='cuda',dtype=torch.float32),last_frame=last_frame,observed_through=observed_through)
    def state(self):
        s=self.session;m=s.model
        return dict(issued=s.k,reveal_pending=s.pending is not None,history=host(s.h).copy(),
                    readout=host(m.theta).copy() if hasattr(m,'theta') else None)
