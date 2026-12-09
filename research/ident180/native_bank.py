"""Reuse an original native output only for exactly the same physical condition and sources."""
from .common import *
class CheckedNative:
    def __init__(self,task,row,native,sources):
        self.native=native;self.i=0;self.calls=0
        self.directory=CACHE/'native'/task/row['stage']/row['file']/str(row['start'])
        self.tag=dict(task=task,sources=sources,initial=row.get('initial'),dt=row['dt'])
        self.directory.mkdir(exist_ok=True,parents=True)
        file=self.directory/'inputs.json';self.cached=file.exists()
        if self.cached:
            v=load(file);assert v['tag']==self.tag;self.entries=v['entries']
        else:self.entries=[]
    def __call__(self,h):
        idx=self.i;self.i+=1;key=sha(host(h).tobytes());p=self.directory/(str(idx)+'.npy')
        if self.cached:
            r=self.entries[idx];assert key==r['h'] and digest(p)==r['file']
            b=torch.from_numpy(np.load(p)).cuda();assert sha(host(b).tobytes())==r['b']
            return b
        b=self.native(h);self.calls+=1;np.save(p,host(b))
        self.entries.append(dict(h=key,b=sha(host(b).tobytes()),file=digest(p)))
        if self.i==9:save(self.directory/'inputs.json',dict(tag=self.tag,entries=self.entries))
        return b
