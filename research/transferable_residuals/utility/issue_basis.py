"""Issue legal antithetic wide-flow and reference directions with one frozen DiPred path."""
import hashlib
import json
from pathlib import Path
import torch
from budget_lib import HERE,draw,restored
from fit_state import device
from common import ROOT as REF,load
from law import Law
from state_data import UNIT,file_hash
ROOT=Path(__file__).resolve().parent
CACHE=ROOT/'cache'


class Directions:
    def __init__(self):
        self.flow=restored('correlated',72,'full',4800)
        self.prior=Law('separable')
        scale=torch.ones((1,2,20,32,64),device='cuda')
        vals=self.prior.sample(scale,4,torch.Generator(device='cuda').manual_seed(19341))
        self.noise=torch.cat([vals,-vals],0)

    @torch.inference_mode()
    def __call__(self,z):
        scale=self.prior.scale(z)
        return draw(self.flow,z,scale,self.noise*scale,4).mean(0),scale


def cache(role):
    p=CACHE/f'{role}.pt'
    rec=json.loads((ROOT/'utility_cache.json').read_text())[role]
    assert file_hash(p)==rec['sha256']
    data=load(role)
    val=torch.load(p,map_location='cpu')
    assert val['rows']==data['rows']
    return data,val


@torch.inference_mode()
def build(roles):
    device()
    maker=Directions()
    CACHE.mkdir(exist_ok=True)
    f=ROOT/'utility_cache.json'
    ledger=json.loads(f.read_text()) if f.exists() else {}
    old=json.loads((REF/'inputs.json').read_text())
    weight=HERE/'budget_correlated_72_full_4800.pt'
    for role in roles:
        d=load(role)
        ans=[maker(z.cuda()) for z in d['z'].split(4)]
        val=dict(rows=d['rows'],wide=torch.cat([a[0] for a in ans]).cpu(),scale=torch.cat([a[1] for a in ans]).cpu())
        p=CACHE/f'{role}.pt'
        torch.save(val,p)
        ledger[role]=dict(sha256=file_hash(p),source_hash=old[role]['cache'],wide_sha256=file_hash(weight),
            source_files=len({r['file'] for r in d['rows']}),windows=len(d['rows']),member_seed=19341,antithetic=8)
        f.write_text(json.dumps(ledger,indent=2))
        print(role,len(d['rows']),flush=True)


if __name__=='__main__':
    import sys
    build(sys.argv[1:] or ['fit','source_selection'])
