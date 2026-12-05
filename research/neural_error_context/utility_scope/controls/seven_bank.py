"""One common issue of the seven immutable deployed competitors on physical fields."""
import hashlib
import json
import os
import sys
from pathlib import Path
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
V5=HERE.parents[1]
for p in (V5,V5.parent/'residual_campaign',V5.parent/'transferable_residuals',V5.parent/'transferable_residuals/reference/history_adapt'):
    if str(p) not in sys.path:sys.path.insert(0,str(p))
from budget_lib import torch as _torch
from dataset_v5 import Reference,iterdata
from spectral_history import SpectralHistory
from spectral_state import prior_fields
from anchored_transfer import Anchor,representation,action
from band_train import MixedField
from band_transfer import BandHead,analyse,deploy
from fit_state import device
from state_data import file_hash
NAMES=('A','A_xonly','anchor_xonly','band','generic','S','q')
ROLES=('fit','sim_fit','source_selection','sim_validation')
CACHE=Path(os.getenv('DIPRED_SEVEN_CACHE','/tmp/dipred-seven-frozen-v6'))
def weights_paths():
    return [V5/'signed/mixed_source'/f'mixed_{arm}_42_1500.pt' for arm in ('signed','xonly','generic')]+[
        V5/'anchor_x_only_multi_42.pt',V5/'band_signed_42.pt',V5/'spec_x_only_orig_42.pt',V5.parent/'transferable_residuals/reference/history_adapt/learned_risk_42.pt',
        V5.parent/'transferable_residuals/mean/biv_42_2250.pt',V5.parent/'residual_joint_law/law_all.pt',V5.parent/'full_field_context/risk_Lwide_42.pt']
def identity(role):
    files=[*weights_paths(),Path(__file__).resolve(),V5/'dataset_v5.py',V5/'signed/mixed_source/field.py',V5/'anchored_transfer.py',V5/'band_transfer.py']
    if role in ('fit','source_selection'):files+=[V5.parent/'residual_state_20x20/results/cache.json',V5.parent/'residual_state_20x20/weights/direct_long_42_best.pt',V5.parent/'residual_state_20x20/weights/normalization.pt']
    else:files += [V5/f'{role}_cache.json',V5/f'{role}_lineage.json']
    return {str(p.relative_to(V5.parent)):file_hash(p) for p in files}

class SevenBank:
    def __init__(self):
        self.hist=SpectralHistory();self.ref=Reference()
        self.mods={}
        for arm in ('signed','xonly','generic'):
            n=MixedField(arm).cuda().eval()
            n.load_state_dict(torch.load(V5/'signed/mixed_source'/f'mixed_{arm}_42_1500.pt',map_location='cuda')['weights'])
            self.mods[arm]=n
        self.anchor=Anchor('x_only').cuda().eval()
        self.anchor.load_state_dict(torch.load(V5/'anchor_x_only_multi_42.pt',map_location='cuda')['weights'])
        self.band=BandHead('signed').cuda().eval()
        self.band.load_state_dict(torch.load(V5/'band_signed_42.pt',map_location='cuda')['weights'])

    @torch.inference_mode()
    def __call__(self,x,b,v):
        h,e=prior_fields(self.hist.hist,x);s=self.hist.from_prior(x,h,e);q=self.ref(x,b,v)
        a=self.mods['signed'](x,q,h,e,s);xo=self.mods['xonly'](x,q,h,e,s);g=self.mods['generic'](x,q,h,e,s)
        f,p,u,r=representation(x,e,h,e,s);anchor=s+action(self.anchor,f,p,u,r)
        by,coords=analyse(x,q,s,a,False);bd=deploy(self.band,by,coords,a)
        return torch.stack((a,xo,anchor,bd,g,s,q),2)

@torch.inference_mode()
def prepare(role):
    if role not in ROLES:raise ValueError('Training cache accepts only the four predeclared source roles')
    ids=identity(role);sub=hashlib.sha256(json.dumps(ids,sort_keys=True).encode()).hexdigest()[:14]
    CACHE.mkdir(parents=True,exist_ok=True);dst=CACHE/f'{role}_{sub}.pt'
    if dst.is_file():return torch.load(dst,map_location='cpu')
    net=SevenBank();arr=[];xs=[];ys=[];meta=[]
    for raw,rows in iterdata(role):
        x,b,v=(raw[k].cuda() for k in ('x','b','v'))
        z=net(x,b,v);assert torch.isfinite(z).all()
        arr.append(z.cpu());xs.append(raw['x']);ys.append(raw['y']);meta.extend(rows)
    payload=dict(rows=meta,x=torch.cat(xs),bank=torch.cat(arr),y=torch.cat(ys),identities=ids)
    tmp=dst.with_suffix('.'+str(os.getpid())+'.tmp');torch.save(payload,tmp);os.replace(tmp,dst)
    p=dict(role=role,cache=dst.name,sha256=file_hash(dst),windows=len(meta),files=len({(r['domain'],r['file']) for r in meta}),identities=ids)
    (HERE/f'{role}_identity.json').write_text(json.dumps(p,indent=2)+'\n')
    print(role,p['windows'],p['files'],flush=True);return payload
if __name__=='__main__':
    import argparse
    a=argparse.ArgumentParser();a.add_argument('roles',nargs='+',choices=ROLES);z=a.parse_args();device()
    for role in z.roles:prepare(role)
