"""Issue from one [N,2,20,32,64] physical prefix. All future data enter exclusively through B.reveal()."""
from .register import HERE,read,sha
from .train import load_head,checkpoint
from .stream import Stream
from .base import Bases

def open_stream(observed,protocol,arm=None,seed=42,provider=None):
    lock=read(HERE/'candidate-lock.json')
    if protocol not in lock['references']:raise ValueError(protocol)
    arm=lock['selected'][protocol] if arm is None else arm
    net=None
    if arm!='reference':
        name=f'{protocol}-{arm}-{seed}'
        if sha(checkpoint(protocol,arm,seed).read_bytes())!=lock['checkpoints'][name]:raise ValueError('Checkpoint identity')
        net=load_head(protocol,arm,seed)
    return Stream(provider or Bases(),lock['references'][protocol],protocol[0],observed.to('cuda'),net)
