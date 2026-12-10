"""Counterfactual frozen-state audit on source selection and five opened panels only."""
import argparse
import numpy as np
import pandas as pd
import torch
from combine_data import ROOT,device
from combine_score import PHASES,batches
from bank_twelve import AugmentedLibrary
from anchored_transfer import Anchor,representation,action

def load(arm,tag):
    n=Anchor(arm).cuda().eval()
    n.load_state_dict(torch.load(ROOT.parent/f'anchor_{arm}_{tag}_42.pt',map_location='cuda')['weights'])
    return n

@torch.inference_mode()
def audit(tag):
    lib=AugmentedLibrary()
    nets={arm:load(arm,tag) for arm in ('signed','blend','x_only','power','amplitude','no_support')}
    rows=[]
    for phase in PHASES:
        for x,b,v,y,ids,_ in batches(phase):
            x,b,v,y=(a.cuda() for a in (x,b,v,y))
            arr,_,e=lib(x,b,v)
            h,s,q=(arr[:,:,i] for i in (8,11,10));d=q-s
            norm=lambda t:t.square().flatten(1).mean(1)
            dot=lambda t,v:(t*v).flatten(1).mean(1)
            denom=norm(d).clamp_min(1e-15);alpha_oracle=(dot(y-s,d)/denom).clamp(0,1)
            original=representation(x,q,h,e,s)
            xonly=representation(x,e,h,e,s)
            removed=representation(x,s,h,e,s)
            # Roll the issued correction 8 pixels in x. Preserves each example's distortion
            # magnitudes and cadence, and does not import another trajectory's future.
            displaced=representation(x,s+d.roll(8,-1),h,e,s)
            for arm,net in nets.items():
                choices={'own':xonly if arm=='x_only' else original}
                if arm=='signed':choices.update(removed=removed,displaced=displaced)
                for key,items in choices.items():
                    update=action(net,*items);p=s+update
                    alpha=dot(update,d)/denom
                    ortho=update-alpha[:,None,None,None,None]*d
                    vals=torch.stack([norm(y-s),norm(y-q),norm(y-p),alpha,alpha_oracle,norm(ortho),norm(update),denom,norm(p-q),dot(y-s,update)],1).cpu()
                    names=['mse_s','mse_q','mse_pred','q_coefficient','oracle_q_coefficient','orthogonal_energy','update_energy','q_direction_energy','distance_to_q','signed_dot']
                    rows.extend({**r,'arm':arm,'intervention':key,**dict(zip(names,a.tolist()))} for r,a in zip(ids,vals))
    f=pd.DataFrame(rows);f.to_csv(ROOT/f'anchor_{tag}_counter_windows.csv.gz',index=False)
    w=f[f.unique].groupby(['phase','split','file','arm','intervention'])[names].mean().reset_index()
    m=w.groupby(['phase','split','arm','intervention'])[names].mean().reset_index()
    m['orthogonal_energy_fraction']=m.orthogonal_energy/m.update_energy.clip(lower=1e-18)
    m['net_rate_vs_s']=100*(1-m.mse_pred/m.mse_s)
    m.to_csv(ROOT/f'anchor_{tag}_counter_summary.csv',index=False);print(m[(m.arm=='signed') & (m.intervention=='own')][['phase','split','q_coefficient','oracle_q_coefficient','orthogonal_energy_fraction','net_rate_vs_s']].to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tag',choices=['orig','multi']);device();audit(p.parse_args().tag)
