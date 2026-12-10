"""Cached single-trajectory field inference, with a separate native-free X-only path."""
import os,sys
from pathlib import Path
if __name__=='__main__' and os.environ.get('DIPRED_MIX_CLI')!='1':
    entry=Path(__file__).resolve();setup=entry.parents[2]/'setup.sh'
    os.execvpe('bash',['bash','-c','source "$1" && shift && exec "$@"','mixed',str(setup),sys.executable,str(entry),*sys.argv[1:]],dict(os.environ,DIPRED_MIX_CLI='1'))
import argparse,hashlib,json
import numpy as np
from io_mixed import HERE,torch,References
from field import MixedField
from issue import Issue
from state_data import UNIT

def make_model(arm):
    if arm in ('tenblend', 'tenfield'):
        from wide_library import TenField
        return TenField(arm)
    return MixedField(arm)

def restore_mixed(tag=None,registry='first_freeze.json'):
    d=json.loads((HERE/registry).read_text());tag=tag or d['candidate'];r=d['models'][tag];ck=HERE/r['filename'];assert hashlib.sha256(ck.read_bytes()).hexdigest()==r['sha256'];obj=torch.load(ck,map_location='cpu');assert obj['update']==r['update'];net=make_model(r['arm']).cuda().eval().requires_grad_(False);net.load_state_dict(obj['weights']);return net
class MixedFields:
    def __init__(self,tag=None,registry='first_freeze.json'):
        self.model=restore_mixed(tag,registry);self.ref=References(self.model.arm!='xonly')
    @torch.inference_mode()
    def predict(self,x,b,v):return self.model(x,*self.ref(x,b,v))
class MixedIssue:
    def __init__(self,tag=None,registry='first_freeze.json'):
        self.f=MixedFields(tag,registry);self.native=None if self.f.model.arm=='xonly' else Issue('strong')
    @torch.inference_mode()
    def predict(self,x):
        if x.ndim==4:x=x[None]
        if self.native is None:return self.f.predict(x,None,None)
        v,z=self.native._prepare(x);b=v-UNIT*z[:,82:122].reshape_as(x);return self.f.predict(x,b,v)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('observed');p.add_argument('output');p.add_argument('--tag');p.add_argument('--registry',default='first_freeze.json');a=p.parse_args();x=torch.as_tensor(np.load(a.observed,allow_pickle=False),device='cuda',dtype=torch.float32);np.save(a.output,MixedIssue(a.tag,a.registry).predict(x).cpu().numpy())
