"""Live one-trajectory field or cached x,b,v application of the source-only history correction."""
import os,sys
from pathlib import Path
if __name__=='__main__' and os.environ.get('DIPRED_CAUSAL_STATE_READY')!='1':
    entry=Path(__file__).resolve()
    os.execvpe('bash',['bash','-c','source "$1" && shift && exec "$@"','history',str(entry.parents[2]/'setup.sh'),sys.executable,str(entry),*sys.argv[1:]],dict(os.environ,DIPRED_CAUSAL_STATE_READY='1'))
import argparse,json,numpy as np
from local_paths import ROOT,torch
from evidence import history_evidence,history_model,sha
from io_mixed import References
from issue_mixed import restore_mixed
from hist_field import HistoryField
from issue import Issue
from state_data import UNIT

class HistoryIssue:
    def __init__(self,tag='signed_42_900'):
        manifest=json.loads((ROOT/'freeze.json').read_text())
        entry=manifest['models'][tag];wp=ROOT/entry['file']
        if sha(wp)!=entry['sha256'] or sha(ROOT/'history.pt')!=manifest['history']:raise ValueError('frozen weight mismatch')
        ck=torch.load(wp,map_location='cpu');self.model=HistoryField(ck['arm']).cuda().eval().requires_grad_(False);self.model.load_state_dict(ck['weights'])
        self.xonly=ck['arm']=='xonly';self.hist=history_model();self.ref=References(not self.xonly)
        self.anchor=restore_mixed('mixed_'+('xonly' if self.xonly else 'signed')+'_42_1500','priority_freeze.json')
        self.native=None
    @torch.inference_mode()
    def from_issued(self,x,b,v):
        q,h,e,s=self.ref(x,b,v);a=self.anchor(x,q,h,e,s);t,bi,r2,mo=history_evidence(self.hist,x)
        # Only the anchor for this arm is read by the head. X-only issues it without q/b/v.
        return self.model(x,q,h,e,s,a,a,t,bi,r2,mo)
    @torch.inference_mode()
    def predict(self,x):
        if x.ndim==4:x=x[None]
        if tuple(x.shape[1:])!=(2,20,32,64):raise ValueError('physical [B,2,20,32,64] or single sample required')
        if self.xonly:return self.from_issued(x,None,None)
        if self.native is None:self.native=Issue('strong')
        v,z=self.native._prepare(x);b=v-UNIT*z[:,82:122].reshape_as(x)
        return self.from_issued(x,b,v)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('observed');p.add_argument('output');p.add_argument('--tag',default='signed_42_900');a=p.parse_args()
    x=torch.as_tensor(np.load(a.observed,allow_pickle=False),device='cuda',dtype=torch.float32);np.save(a.output,HistoryIssue(a.tag).predict(x).cpu().numpy())
