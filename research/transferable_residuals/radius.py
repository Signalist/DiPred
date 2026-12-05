"""Fit/calibrate a prospective sufficient-condition diagnostic from observed history alone."""
import argparse
import json
import numpy as np
import pandas as pd
import torch
from torch import nn
from common import legal
from external_data import ROOT,CACHE
from history_bridge import history_gate_inputs,restore_parts
from prefix_reliability import batch
from mean.mean_model import restore
from law import Law
from fit_state import device,probability


def features(x,q,model):
    f,r,h=history_gate_inputs(model,x,q)
    power=(q-h).square().flatten(1).mean(1)
    variance=(x-x.mean(2,keepdim=True)).square().flatten(1).mean(1).clamp_min(1e-12)
    raw=(f[...,6]+f[...,8]).exp();measured=raw.flatten(1).mean(1).clamp_min(1e-12)
    # Each listed feature derives solely from X and the frozen X-only history model.
    pooled=torch.stack([f[...,i].mean((1,2,3,4)) for i in [0,1,4,6,8]]+[f[...,6].std((1,2,3,4)),(measured/variance).log()],1)
    return pooled,h,power,variance,measured


class PredictRisk(nn.Module):
    def __init__(self,arm):
        super().__init__();self.arm=arm;self.read=nn.Sequential(nn.Linear(7,16),nn.Tanh(),nn.Linear(16,1))
        nn.init.zeros_(self.read[-1].weight);nn.init.zeros_(self.read[-1].bias)

    def forward(self,f,var,measured):
        if self.arm=='unmeasured':
            f=f.clone();f[:,[3,5,6]]=0
        prior=measured if self.arm=='measured' else var
        return prior.log()+self.read(f).squeeze(1)


@torch.no_grad()
def collect(role):
    model=restore_parts('learned_risk',42);law=Law('separable');loc=restore('biv',42,2250);items=[]
    if role in ('fit','source_selection'):
        x,q,y,met=batch(role);blocks=[(x[j:j+5],q[j:j+5],y[j:j+5],met[j:j+5]) for j in range(0,len(x),5)]
    else:
        blocks=[]
        for rec in json.loads((ROOT/f'{role}_cache.json').read_text())['records']:
            d=torch.load(CACHE/role/rec['cache'],map_location='cuda');z=legal(d['x'],d['b'],d['v']);q=d['v']+loc.location(z,law.scale(z))
            meta=[dict(file=rec['file'],re=rec['group'],domain=rec['domain'],origin=o) for o in rec['origins']];blocks.append((d['x'],q,d['y'],meta))
    rows=[]
    for x,q,y,meta in blocks:
        f,h,d,var,r=features(x,q,model);eh=(y-h).square().flatten(1).mean(1);eq=(y-q).square().flatten(1).mean(1)
        items.append((f,d,var,r,eh,eq));rows+=meta
    return tuple(torch.cat(col) for col in zip(*items)),rows


def train():
    device();tr,rm=collect('fit');va,vm=collect('source_selection');weights=torch.as_tensor(probability(rm),dtype=torch.float32,device='cuda')
    models={};f,d,var,r,eh,eq=tr;fv,dv,vv,rv,ev,eqv=va
    for arm in ['measured','unmeasured']:
        torch.manual_seed(1935);net=PredictRisk(arm).cuda();optimizer=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.001)
        for k in range(600):
            loss=(((net(f,var,r)-eh.log()).square())*weights).sum();optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
        with torch.no_grad():factor=float(torch.quantile(ev/net(fv,vv,rv).exp(),.9))
        torch.save(dict(weights=net.state_dict(),factor=factor),ROOT/f'radius_{arm}.pt')
        models[arm]=factor
    models['variance']=float(torch.quantile(ev/vv,.9));models['fixed']=float(torch.quantile(ev,.9))
    (ROOT/'radius_calibration.json').write_text(json.dumps(dict(factors=models,quantile=.9,source_fit_windows=len(rm),source_calibration_windows=len(vm),formula='flag if mean square distance > 4 * upper mean square risk'),indent=2)+'\n')


def score(role):
    device();a,meta=collect(role);f,d,v,r,eh,eq=a;cal=json.loads((ROOT/'radius_calibration.json').read_text())['factors'];out=[]
    for arm in cal:
        if arm in ('variance','fixed'):upper=v*cal[arm] if arm=='variance' else v.new_full(v.shape,cal[arm])
        else:
            net=PredictRisk(arm).cuda().eval();net.load_state_dict(torch.load(ROOT/f'radius_{arm}.pt')['weights'])
            with torch.no_grad():upper=cal[arm]*net(f,v,r).exp()
        z=pd.DataFrame(meta).assign(arm=arm,upper_risk=upper.cpu().numpy(),observed_distance2=d.cpu().numpy(),history_mse=eh.cpu().numpy(),biv_mse=eq.cpu().numpy(),flag=(d>4*upper).cpu().numpy())
        z['covered']=z.history_mse<=z.upper_risk;z['history_wins']=z.history_mse<z.biv_mse;z['diagnostic_policy_mse']=np.where(z.flag,z.history_mse,z.biv_mse)
        out.append(z)
    pd.concat(out).to_csv(ROOT/f'{role}_radius_windows.csv',index=False)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('roles',nargs='+');a=p.parse_args()
    for phase in a.roles:
        if phase=='train':train()
        else:score(phase)
