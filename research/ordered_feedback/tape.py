"""Cache immutable reference fields only. A cached histories are used exclusively in initialization."""
import os
import time
import torch
from .register import CACHE, HERE, RESULT, read, save, sha
from .stream import Stream

@torch.no_grad()
def tape(provider, role, protocol, method, data, rows):
    folder=CACHE/'reference-tapes'
    folder.mkdir(parents=True,exist_ok=True)
    identity=sha(('|'.join(r['window_sha'] for r in rows)+method+protocol+read(HERE/'source-lock.json')['commit']).encode())
    path=folder/(identity+'.pt')
    if path.exists():
        return torch.load(path,map_location='cpu')
    started=time.monotonic()
    parts=[]
    for i in range(0,len(data),5):
        uv=data[i:i+5]
        stream=Stream(provider,method,protocol[:1],uv[:,:,:20].cuda())
        fields=[]
        for j in range(9):
            fields.append(stream.issue().cpu())
            if protocol.startswith('B'):stream.reveal(uv[:,:,20*j+20:20*j+40].cuda())
        parts.append(torch.stack(fields,1))
    fields=torch.cat(parts)
    tmp=path.with_suffix(f'.{os.getpid()}.tmp')
    torch.save(fields,tmp);os.replace(tmp,path)
    save(RESULT/(role+'-'+protocol+'-tape.json'),dict(identity=identity,field_sha=sha(fields.numpy().tobytes()),seconds=time.monotonic()-started,method=method))
    return fields

class Refreshed:
    """B's frozen reference observes the same history and maintains its own original feedback stream."""
    def __init__(self,data,fields):
        self.data,self.fields=data,fields
    def batch(self,i,n):
        return Refreshed(self.data[i:i+n],self.fields[i:i+n])
    def issue(self,method,x,h,j):
        expected=self.data[:,:,20*j:20*j+20].to(h.device)
        if not torch.equal(expected,h):
            raise ValueError('Reference tape requires the matching refreshed history')
        return self.fields[:,j].to(h.device)
