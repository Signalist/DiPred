"""Post-score diagnostic, holding trained weights fixed and isolating the signed field action."""
import argparse
import numpy as np
import pandas as pd
import torch
from score_panel import ROOT
from panel_data import iteration
from seven_bank import SevenBank
from scope_issue import restore
from network import representation,physical
from utility_scope.dynamics.train import batches
from fit_state import device

def inputs(phase):
    if phase in ('well_confirmation','well_replication','seoul'):
        if phase=='seoul':
            from seoul_panel import iteration as seoul
            records=seoul()
        else:records=iteration(phase.split('_',1)[1])
        net=SevenBank()
        for obs,y,rows in records:
            x,b,v=(obs[k].cuda() for k in ('x','b','v'))
            yield x,net(x,b,v),y,rows
    else:
        yield from batches(phase)

@torch.inference_mode()
def main(phase):
    device()
    model=restore('field')
    output=[]
    for x,bank,y,meta in inputs(phase):
        x,bank,y=(z.cuda() for z in (x,bank,y))
        f,dirs,base=representation(x,bank,'full')
        cof=model(f)
        center=base+physical((cof[...,:7,None]*dirs[...,:7,:]).sum(-2))
        direction=physical((cof[...,7:,None]*dirs[...,7:,:]).sum(-2))
        for name,sl in [('all',slice(None)),('first5',slice(5)),('last5',slice(-5,None))]:
            e=(y-center)[:,:,sl];d=direction[:,:,sl]
            mse=lambda z:z.square().flatten(1).mean(1)
            dot=lambda a,b:(a*b).flatten(1).mean(1)
            err,energy,align=mse(e),mse(d),dot(e,d)
            mu_e,mu_d=e.mean(2,keepdim=True),d.mean(2,keepdim=True)
            pr=mse(e-d);assert torch.allclose(pr,err+energy-2*align,atol=3e-8,rtol=2e-5)
            info=dict(center=err,full=pr,action_energy=energy,alignment=align,
                      delta_mean=2*dot(mu_e,mu_d)-mse(mu_d),
                      delta_dynamic=2*dot(e-mu_e,d-mu_d)-mse(d-mu_d),
                      oracle_scalar=align/energy.clamp_min(1e-25),
                      oracle_gain=align.square()/energy.clamp_min(1e-25),
                      prefix_activity=mse(x[:,:,1:]-x[:,:,:-1]),
                      bank_disagreement=mse(bank[:,:,3]-base),
                      native_mix=cof[:,:, :,:,[0,3,4,6]].sum(-1).flatten(1).mean(1))
            for i,r in enumerate(meta):
                output.append(dict(**r,segment=name,**{k:float(v[i]) for k,v in info.items()}))
    df=pd.DataFrame(output)
    df.to_csv(ROOT/(phase+'_action_audit.csv.gz'),index=False)
    # Ratios use file-averaged alignment and energy, not the average of unstable per-window ratios.
    cols=['center','full','action_energy','alignment','delta_mean','delta_dynamic','native_mix','oracle_gain']
    tab=df.groupby(['domain','file','segment'])[cols].mean().groupby(['domain','segment']).mean()
    tab['fixed_action_gain_pct']=100*(1-tab.full/tab.center)
    tab['optimal_common_scale']=tab.alignment/tab.action_energy
    tab.to_csv(ROOT/(phase+'_action_summary.csv'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phases',nargs='+')
    for phase in p.parse_args().phases:main(phase)
