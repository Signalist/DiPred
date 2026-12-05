"""Per-window internal-state correction from only physical observed velocities and one frozen b."""
import os,sys
from pathlib import Path
if __name__=='__main__' and os.environ.get('DIPRED_SHADOW_CLI')!='1':
    exe=Path(__file__).resolve();os.execvpe('bash',['bash','-c','source "$1" && shift && exec "$@"','shadow',str(exe.parent/'env.sh'),sys.executable,str(exe),*sys.argv[1:]],dict(os.environ,DIPRED_SHADOW_CLI='1'))
import argparse,json,torch,numpy as np
from shadow_data import HERE,HistoryReference,sha,device
from shadow_net import Shadow
from no_support import without_support
from active_history import ActiveHistory
from flow import Native

class ShadowIssue:
    def __init__(self,tag='adapt_42_900',center='fforma6'):
        device();folder=HERE if center=='fforma6' else HERE/'strong'
        if center not in ('fforma6','strong'):raise ValueError('invalid center')
        registry='ordinary_comparator.json' if center=='strong' and tag=='no_update_42_900' else 'freeze.json'
        reg=json.loads((folder/registry).read_text())['models'][tag];fn=folder/(tag+'.pt')
        assert sha(fn)==reg['sha256'];c=torch.load(fn,map_location='cpu');assert c['step']==reg['step']
        self.arm=c['arm'];cls=ActiveHistory if c['arm']=='history_active' else Shadow
        self.net=cls(c['arm']).cuda().eval().requires_grad_(False);self.net.load_state_dict(c['weights'])
        if center=='strong':
            from strong_anchor import StrongHistory
            self.ref=StrongHistory()
        else:self.ref=HistoryReference()
        self.native=None
    @torch.inference_mode()
    def from_issued(self,x,b):
        if self.arm=='no_update':return without_support(self.net,x,b,self.ref(x))
        fields=[self.ref(x[:,:,:k])[:,:,:20-k if k<20 else 20] for k in (8,12,20)]
        return self.net(x,b,*fields)
    def from_fields(self,x,b,v):
        # The common batch adapter supplies v. This model only needs the existing native b.
        return self.from_issued(x,b)
    @torch.inference_mode()
    def predict(self,x):
        if x.ndim==4:x=x[None]
        if x.shape[1:]!=(2,20,32,64):raise ValueError('physical [B,2,20,32,64] required')
        b=None
        if self.arm not in ('history','history_active'):
            if self.native is None:self.native=Native()
            b=self.native(x)
        return self.from_issued(x,b)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('observed');a.add_argument('output');a.add_argument('--tag',default='adapt_42_900');a.add_argument('--center',choices=['fforma6','strong'],default='fforma6');z=a.parse_args()
    x=torch.tensor(np.load(z.observed,allow_pickle=False),device='cuda',dtype=torch.float32);np.save(z.output,ShadowIssue(z.tag,z.center).predict(x).cpu().numpy())
