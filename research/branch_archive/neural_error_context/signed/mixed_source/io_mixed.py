"""Construct cached, legal S/H/E/q and true source targets using the authorized v5 loader."""
from pathlib import Path
import os,sys,hashlib,json,torch
HERE=Path(__file__).resolve().parent
SIGNED=HERE.parent
V5=SIGNED.parent
for p in [V5,SIGNED]:
    if str(p) not in sys.path:sys.path.insert(0,str(p))
from paths import TRANSFER
from dataset_v5 import iterdata,Reference,OLD_PHASES
from spectral_history import SpectralHistory
from spectral_state import prior_fields
from fit_state import device
from state_data import file_hash,OUT
CACHE=Path(os.environ.get('DIPRED_V5_SIGNED_MIX','/tmp/dipred-v5-signed-mixed-source'))

def identity(role):
    if role in ('fit','source_selection'):
        p=OUT/'cache.json'
    elif role in ('sim_fit','sim_validation'):p=V5/(role+'_cache.json')
    elif role in OLD_PHASES:p=TRANSFER/(role+'_cache.json')
    else:raise ValueError(role)
    result=dict(role=role,manifest=file_hash(p),biv=file_hash(TRANSFER/'mean/biv_42_2250.pt'),H=file_hash(TRANSFER/'reference/history_adapt/learned_risk_42.pt'),S=file_hash(V5/'spec_x_only_orig_42.pt'),reference=file_hash(V5/'spectral_history.py'),sha_data=file_hash(Path(__file__)))
    if role in ('sim_fit','sim_validation'):
        result['unique_content_ledger']=file_hash(V5/f'{role}_lineage.json')
        result['dataset_loader']=file_hash(V5/'dataset_v5.py')
    return result

class References:
    def __init__(self,use_q=True):
        self.spec=SpectralHistory();self.biv=Reference() if use_q else None
    @torch.no_grad()
    def __call__(self,x,b,v):
        h,e=prior_fields(self.spec.hist,x);s=self.spec.from_prior(x,h,e);q=self.biv(x,b,v) if self.biv is not None else s
        return q,h,e,s
@torch.no_grad()
def get(role):
    d=identity(role);CACHE.mkdir(parents=True,exist_ok=True);p=CACHE/(role+'_'+hashlib.sha256(json.dumps(d,sort_keys=True).encode()).hexdigest()[:16]+'.pt')
    if p.exists():
        z=torch.load(p,map_location='cpu');assert z['identity']==d;return z
    cols={k:[] for k in ['x','y','q','h','e','s']};rows=[];engine=References()
    for raw,meta in iterdata(role):
        x,b,v=[raw[k].cuda() for k in ('x','b','v')];q,h,e,s=engine(x,b,v)
        for key,val in zip(cols,[x,raw['y'],q,h,e,s]):cols[key].append(val.cpu())
        rows+=meta
    out=dict(inputs={k:torch.cat(v) for k,v in cols.items()},rows=rows,identity=d);tmp=p.with_suffix('.'+str(os.getpid())+'.tmp');torch.save(out,tmp);tmp.replace(p);print('built source arrays',role,len(rows),flush=True);return out
if __name__=='__main__':
    device()
    for role in sys.argv[1:]:get(role)
