"""The six-expert FFORMA route reads observed data only; the native field is supplied at issue time."""
import hashlib,json,os
from pathlib import Path
import torch,numpy as np,pandas as pd
from dataset_v5 import iterdata
from history import features
from combine_data import meta,expand_weights
from combine_fit import xgb,soft
from fit_state import device
from train_controls import weights
HERE=Path(__file__).resolve().parent
V5=HERE.parents[1]
ROLES=('fit','sim_fit','source_selection','sim_validation')
CUTS=(8,12,20)
CACHE=Path(os.getenv('DIPRED_SHADOW_CACHE','/tmp/dipred-shadow-operator'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

class HistoryReference:
    def __init__(self):
        self.tree=xgb.Booster(params={'nthread':2});self.tree_path=V5/'combination/multi/combine_fforma6.json';self.tree.load_model(str(self.tree_path));self.tree.set_param({'nthread':2})
    @torch.inference_mode()
    def __call__(self,x):
        if not 4<=x.shape[2]<=20:raise ValueError('history length must lie between 4 and 20')
        # The immutable tree expects 20 historical feature slots. Left-extension is observable.
        full=torch.cat((x[:,:,:1].expand(-1,-1,20-x.shape[2],-1,-1),x),2)
        f=features(full);_,s,m,norm,_=f;arr=m[:,:,None]+s[:,:,None,None]*norm
        z=meta(full,arr,f).cpu().numpy();roll=self.tree.inplace_predict(np.ascontiguousarray(z.reshape(-1,z.shape[-1])),predict_type='margin');w=torch.from_numpy(soft(roll).reshape(*z.shape[:-1],arr.shape[2])).to(x.device)
        return (arr*expand_weights(w)).sum(2)

def get(role,limit_train=True):
    if role not in ROLES:raise ValueError('only registered source subsets')
    cache_id=json.loads((V5/'utility_scope/controls'/(role+'_identity.json')).read_text())['sha256']
    key=hashlib.sha256((sha(__file__)+cache_id+sha(V5/'combination/multi/combine_fforma6.json')).encode()).hexdigest()[:15]
    CACHE.mkdir(exist_ok=True);dst=CACHE/(role+'_'+key+'.pt')
    if dst.exists():return torch.load(dst,map_location='cpu')
    eng=HistoryReference();rows=[];values={k:[] for k in ('x','b','y','ff8','ff12','ff20')}
    for data,rec in iterdata(role):
        x=data['x'].cuda()
        for k in ('x','b','y'):values[k].append(data[k].cpu())
        for t in CUTS:values['ff'+str(t)].append(eng(x[:,:,:t])[:,:,:20-t if t<20 else 20].cpu())
        rows+=rec
    out=dict(arrays={k:torch.cat(v) for k,v in values.items()},rows=rows);tmp=dst.with_suffix('.'+str(os.getpid())+'.tmp');torch.save(out,tmp);os.replace(tmp,dst)
    (HERE/(role+'_identity.json')).write_text(json.dumps(dict(role=role,windows=len(rows),files=len({(r['domain'],r['file']) for r in rows}),source_cache=cache_id,sha=sha(dst),fforma_tree=sha(eng.tree_path),origin_hash=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()),indent=2)+'\n')
    print(role,len(rows),flush=True);return out

if __name__=='__main__':
    device()
    for role in ROLES:get(role)
