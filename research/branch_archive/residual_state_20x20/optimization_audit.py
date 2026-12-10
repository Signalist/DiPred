"""Score the fitted heads on all original training trajectories and audit budgets."""
import json
import numpy as np
import pandas as pd
import torch

from state_data import HERE, OUT, UNIT, pack
from fit_state import device, load_split, normalize, restored
from evaluate import SEEDS

@torch.inference_mode()
def run():
    device()
    arms=['fir','k1','k4']
    stats=torch.load(HERE/'weights/normalization.pt',map_location='cuda')
    base=restored('direct_long',42)
    simple=restored('simple_fit',42)
    nets={(a,s):restored(a,s) for a in arms for s in SEEDS}
    rows=[]
    for role in ['fit','source_selection']:
        data=load_split(role)
        for i in range(0,len(data['rows']),12):
            sl=slice(i,i+12)
            x=normalize({'f':data['f'][sl]},stats)
            y=pack((data['y'][sl].cuda()-data['b'][sl].cuda())/UNIT)
            d=base(x)[0]
            heads={('native',0):torch.zeros_like(d),('direct',42):d,('simple_fit',42):simple(x)[0]}
            heads.update({(a,s):d+m(x)[0] for (a,s),m in nets.items()})
            for (a,s),v in heads.items():
                e=(v-y).square().mean((2,3,4)).cpu().numpy()*UNIT**2
                for meta,leads in zip(data['rows'][sl],e):
                    rows.append(dict(**meta,arm=a,seed=s,split=role,mse=leads.mean(),first=leads[0],late=leads[-5:].mean()))
    pd.DataFrame(rows).to_csv(OUT/'optimization_fit_held.csv.gz',index=False)
    budget=[]
    for folder in [HERE,HERE/'budget_extension']:
        for f in sorted((folder/'results').glob('val_*.json')):
            curve=pd.DataFrame(json.loads(f.read_text()))
            for end in [400,800,1200,1600,1800,3600,6000,8000]:
                if end>curve.step.max(): continue
                eligible=curve[curve.step<=end]
                selected=eligible.loc[eligible.mse.idxmin()]
                budget.append(dict(study=folder.name,run=f.stem[4:],budget=end,selected=int(selected.step),
                    best_mse=selected.mse,last_mse=eligible.iloc[-1].mse))
    pd.DataFrame(budget).to_csv(OUT/'budgets.csv',index=False)

if __name__=='__main__':
    run()

