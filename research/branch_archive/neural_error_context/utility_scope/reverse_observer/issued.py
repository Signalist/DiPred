"""Construct the same six directions in physical units for every training and scoring arm."""
import argparse,hashlib,json
from pathlib import Path
import torch
from utility_scope.score_panel import ROOT
from utility_scope.shadow_operator.shadow_data import HistoryReference
from seven_bank import SevenBank,identity
from scope_issue import HistoryBank
from spectral_state import prior_fields
from expanded import HERE,CACHE,iterate
from dataset_v5 import iterdata
from fit_state import device
from state_data import file_hash
SOURCES=('fit','sim_fit','source_selection','sim_validation','train','valid')
EXTERNAL=('well_confirmation','well_replication','seoul','convection','confirmation','replication')
LABELS=['fforma6','empirical','T','X','A','B','Q']
class Library:
    def __init__(self,history=False):
        self.ff=HistoryReference();self.history=history
        self.bank=HistoryBank() if history else SevenBank()
    @torch.inference_mode()
    def __call__(self,x,b=None,v=None):
        f=self.ff(x)
        if self.history:
            z=self.bank(x)
            _,e=prior_fields(self.bank.spec.hist,x)
        else:
            z=self.bank(x,b,v)
            _,e=prior_fields(self.bank.hist.hist,x)
        return torch.stack((f,e,z[:,:,2],z[:,:,1],z[:,:,0],z[:,:,3],z[:,:,6]),2)

def stream(role):
    if role in ('train','valid'):return iterate(role)
    if role.startswith('well_'):
        from panel_data import iteration
        it=iteration(role.split('_',1)[1])
    elif role=='seoul':
        from seoul_panel import iteration
        it=iteration()
    elif role=='convection':
        from cohorts.rayleigh.rb_panel import iteration
        it=iteration()
    else:return iterdata(role)
    return ((dict(raw,y=y),rows) for raw,y,rows in it)

def source_id(role):
    r=ROOT.parent
    deps=[HERE/'issued.py',Path(__file__).resolve().parents[1]/'shadow_operator/shadow_data.py',r/'combination/multi/combine_fforma6.json',ROOT/'controls/seven_bank.py',ROOT/'cohorts/well_confirmation_freeze.json']
    if role in ('fit','sim_fit','source_selection','sim_validation'):ids=identity(role)
    else:
        ids={}
        if role in ('train','valid'):deps+=[HERE/'expanded_ledger.json']
        elif role in ('confirmation','replication'):deps+=[r/(role+'_cache.json')]
        elif role=='convection':deps+=[ROOT/'cohorts/rayleigh/cache.json']
        elif role=='seoul':deps+=[ROOT/'cohorts/seoul_cache.json']
        else:deps+=[ROOT/'cohorts'/(role+'_cache.json')]
    return {**ids,**{str(p.relative_to(r.parent)):file_hash(p) for p in deps}}

def bundle(role):
    key=source_id(role)
    code=hashlib.sha256(json.dumps(key,sort_keys=True).encode()).hexdigest()[:16]
    folder=CACHE/'issued';folder.mkdir(exist_ok=True,parents=True)
    path=folder/f'{role}_{code}.pt'
    if path.exists():return torch.load(path,map_location='cpu')
    net=Library();store=[];rs=[]
    with torch.inference_mode():
        for obs,rows in stream(role):
            x,b,v,y=(obs[k].cuda() for k in ('x','b','v','y'))
            z=net(x,b,v)
            store.append((x.cpu(),z.cpu(),y.cpu()));rs.extend(rows)
    pack=dict(rows=rs,data=[torch.cat(items) for items in zip(*store)],source=key)
    tmp=path.with_suffix('.part');torch.save(pack,tmp);tmp.replace(path)
    (HERE/(role+'_identity.json')).write_text(json.dumps(dict(labels=LABELS,payload=key,cache=path.name,sha=file_hash(path),windows=len(rs)),indent=2)+'\n')
    print(role,len(rs),flush=True);return pack
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('roles',nargs='+');a=p.parse_args();device()
    for r in a.roles:bundle(r)
