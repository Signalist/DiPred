"""One 20-frame DiPred trajectory, then source-trained BIV and history-based combination."""
import hashlib
import json
import os
from pathlib import Path
import sys

if __name__=='__main__' and os.environ.get('DIPRED_REL_CLI_READY')!='1':
    p=Path(__file__).resolve()
    setup=p.parents[2]/'setup.sh'
    os.execvpe('bash',['bash','-c','source "$1" && shift && exec "$@"','dipred-rel',
        str(setup),sys.executable,str(p),*sys.argv[1:]],dict(os.environ,DIPRED_REL_CLI_READY='1'))
import argparse
import numpy as np
from risk_net import HERE,PrefixRisk,torch
sys.path.insert(0,str(HERE.parent))
from issue_mean import DirectIssue

def from_freeze(seed=42,arm=None,family='base'):
    filename='freeze.json' if family=='base' else f'{family}_issuance.json'
    lock=json.loads((HERE/filename).read_text())
    tag=arm or lock['source_selected']
    rec=lock['models'][f'{tag}_{seed}']
    path=HERE/rec['filename']
    if hashlib.sha256(path.read_bytes()).hexdigest()!=rec['sha256']:raise ValueError(path)
    ck=torch.load(path,map_location='cuda')
    if ck['step']!=rec['step'] or ck['seed']!=seed:
        raise ValueError(f'Frozen model identity mismatch in {path}')
    kind=ck['arm']
    if kind.startswith('phase'):
        from phase_gate import PhaseGate
        net=PhaseGate(kind)
    elif kind.startswith('anchor_'):
        from anchored_risk import AnchoredRisk
        net=AnchoredRisk(kind)
    elif kind.startswith('trend') or kind=='hist_clean':
        from trend_net import TrendMix
        net=TrendMix(kind)
    else:
        net=PrefixRisk(kind)
    net=net.cuda().eval().requires_grad_(False)
    net.load_state_dict(ck['weights'])
    return net

class ReliabilityIssue:
    def __init__(self,seed=42,arm=None,family='trend'):
        self.biv=DirectIssue('biv',42,2250)
        self.net=from_freeze(seed,arm,family)
    @torch.inference_mode()
    def predict(self,x):
        return self.net(x,self.biv.predict(x))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('observed');p.add_argument('output')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--family',choices=['base','trend','anchor','phase'],default='trend')
    args=p.parse_args()
    x=torch.as_tensor(np.load(args.observed,allow_pickle=False),device='cuda',dtype=torch.float32)
    out=ReliabilityIssue(args.seed,family=args.family).predict(x[None] if x.ndim==4 else x)
    np.save(args.output,out.cpu().numpy())
