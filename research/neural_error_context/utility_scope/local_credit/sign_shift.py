"""Offline sign/volume diagnostics after freezing. No target-dependent coefficients are deployed."""
import json
import numpy as np
import pandas as pd
import torch
from local_credit_model import HERE,LIB
from prepare_credit import ROLES,DEV
from train_credit import dataset
def run():
    rows=[]
    for role in (*ROLES,*DEV):
        raw=dataset(role);_,g,a,base=raw['tensors']
        meta=pd.DataFrame(raw['meta'])
        for name in ('native1','extra1','space1','time1'):
            k=LIB[name][0];aa=a[:,:,k];gg=g[:,:,k,k];oo=(aa/gg.clamp_min(1e-20)).clamp(-1,1);best=(2*aa*oo-gg*oo.square()).clamp_min(0)
            d=meta.copy();d['base']=base.mean(1);d['alignment']=aa.mean(1);d['energy']=gg.mean(1);d['bounded_local']=best.mean(1);d['neg_power']=(best*(aa<0)).mean(1);d['negative_block_fraction']=(aa<0).float().mean(1)
            cols=['base','alignment','energy','bounded_local','neg_power','negative_block_fraction']
            t=d.groupby(['domain','file'])[cols].mean().groupby('domain').mean()
            for dom,z in t.iterrows():
                oracle=np.clip(z.alignment/max(z.energy,1e-20),-1,1)
                rows.append(dict(role=role,domain=dom,kind=name,**z.to_dict(),oracle_constant=oracle,oracle_constant_gain_pct=100*(2*oracle*z.alignment-oracle**2*z.energy)/z.base,oracle_local_pct=100*z.bounded_local/z.base,oracle_gain_mass_needing_negative_weight=z.neg_power/max(z.bounded_local,1e-20)))
    pd.DataFrame(rows).to_csv(HERE/'lawful_weight_vs_target_sign.csv',index=False)
if __name__=='__main__':torch.set_num_threads(1);run()
