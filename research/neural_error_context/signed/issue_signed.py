"""Single-trajectory physical inference; field interface accepts existing x,b,v without sampling."""
import os,sys
from pathlib import Path
if __name__=='__main__' and os.environ.get('DIPRED_V5_SIGNED_BOOT')!='1':
    entry=Path(__file__).resolve();setup=entry.parents[2]/'transferable_residuals'/'setup.sh'
    os.execvpe('bash',['bash','-c','source "$1" && shift && exec "$@"','signed',str(setup),sys.executable,str(entry),*sys.argv[1:]],dict(os.environ,DIPRED_V5_SIGNED_BOOT='1'))
import argparse,json,hashlib
import numpy as np
from paths import HERE
from operator_net import build_model,torch
from readout_parts import restore_parts
from common import legal
from mean.mean_model import restore
from law import Law
from issue import Issue

def load_net(tag,registry='e1_freeze.json'):
    lock=json.loads((HERE/registry).read_text());rec=lock['models'][tag];p=HERE/rec['file']
    if hashlib.sha256(p.read_bytes()).hexdigest()!=rec['sha256']:raise ValueError('checkpoint SHA changed')
    ck=torch.load(p,map_location='cpu');assert ck['step']==rec['update']
    net=build_model(ck['arm']);net.load_state_dict(ck['weights']);return net.eval().cuda().requires_grad_(False)

class SignedFields:
    def __init__(self,tag=None,registry='e2_freeze.json'):
        if tag is None:tag=json.loads((HERE/registry).read_text())['candidate']
        self.net=load_net(tag,registry);self.history=restore_parts('learned_risk',42)
        if not self.net.arm.endswith('xonly'):self.location=restore('biv',42,2250);self.scale=Law('separable')
    @torch.inference_mode()
    def with_legal(self,x,v,z):
        h=self.history(x)
        if self.net.arm.endswith('xonly'):return self.net(x,h,h)
        q=v+self.location.location(z,self.scale.scale(z));return self.net(x,q,h)
    @torch.inference_mode()
    def predict(self,x,b,v):return self.with_legal(x,v,legal(x,b,v))

class SignedIssue:
    def __init__(self,tag=None,registry='e2_freeze.json'):
        self.fields=SignedFields(tag,registry)
        self.native=None if self.fields.net.arm.endswith('xonly') else Issue('strong')
    @torch.inference_mode()
    def predict(self,x):
        if x.ndim==4:x=x[None]
        if self.native is None:
            h=self.fields.history(x);return self.fields.net(x,h,h)
        v,z=self.native._prepare(x);return self.fields.with_legal(x,v,z)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('observed');parser.add_argument('output');parser.add_argument('--tag');parser.add_argument('--registry',default='e2_freeze.json');a=parser.parse_args()
    x=torch.as_tensor(np.load(a.observed,allow_pickle=False),dtype=torch.float32,device='cuda');np.save(a.output,SignedIssue(a.tag,a.registry).predict(x).cpu().numpy())
