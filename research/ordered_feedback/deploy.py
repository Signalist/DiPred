"""Issue from one [N,2,20,32,64] physical prefix. All future data enter exclusively through B.reveal()."""
from operator import index
from .register import HERE,read,sha
from .train import load_head,checkpoint
from .stream import Stream
from .base import Bases

class ForecastStream(Stream):
    @property
    def next_issue_frames(self):
        if self.j>=9 or self.pending is not None:return None
        start=self.origin+20*(self.j+1)
        return start,start+19

    @property
    def awaiting_reveal_frames(self):
        if self.pending is None:return None
        start=self.origin+20*self.j
        return start,start+19

    def issue(self,first_frame=None):
        if first_frame is not None and self.next_issue_frames!=(first_frame,first_frame+19):
            raise ValueError('Forecast timestamp does not match the next complete block')
        return super().issue()

    def reveal(self,truth,first_frame=None):
        if first_frame is not None and self.awaiting_reveal_frames!=(first_frame,first_frame+19):
            raise ValueError('Measurement timestamp does not match the outstanding publication')
        return super().reveal(truth)

def open_stream(observed,protocol,arm=None,seed=42,provider=None,origin=0):
    lock=read(HERE/'candidate-lock.json')
    if protocol not in lock['references']:raise ValueError(protocol)
    arm=lock['selected'][protocol] if arm is None else arm
    net=None
    if arm!='reference':
        name=f'{protocol}-{arm}-{seed}'
        if sha(checkpoint(protocol,arm,seed).read_bytes())!=lock['checkpoints'][name]:raise ValueError('Checkpoint identity')
        net=load_head(protocol,arm,seed)
    stream=ForecastStream(provider or Bases(),lock['references'][protocol],protocol[0],observed.to('cuda'),net)
    stream.origin=index(origin)
    return stream
