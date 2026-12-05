"""Train the gate on five conditions using the condition-excluded BIV, transition and defect coefficients."""
import json
import numpy as np
import pandas as pd
import torch
from hindcast_gate import collect,fit_model,weights,score,ROOT,preload,device,restore_biv
from biv_condition_holdout import subset
from dynamics import Evolution


def main():
    device();a=preload('fit');hidden={11420.,24204.}
    tr=subset(a,[i for i,r in enumerate(a[-1]) if r['re'] not in hidden])
    te=subset(a,[i for i,r in enumerate(a[-1]) if r['re'] in hidden])
    b=restore_biv('biv',42,2250);b.load_state_dict(torch.load(ROOT.parent/'mean/fit_holdout/biv_42_2250.pt')['weights'])
    op=Evolution().cuda().eval();op.load_state_dict(torch.load(ROOT/'utility_evolution_5conditions.pt')['weights'])
    lin=torch.load(ROOT/'utility_linear_5conditions.pt')
    co=torch.tensor(json.loads((ROOT/'utility_biv_5conditions.json').read_text())['two']['evolution'],device='cuda')
    d=collect(tr,op,b,lin,co)
    model={k:fit_model(d,k) for k in ['proxy','skill']};wt=weights(d)
    model['global']=float(np.clip((wt@d['align'])/(wt@d.energy),0.,1.))
    (ROOT/'utility_hindcast_5condition_weights.json').write_text(json.dumps(model,indent=2))
    parts=[]
    for role,data in [('fit_five',d),('held_two',collect(te,op,b,lin,co)),('source_three',collect(preload('source_selection'),op,b,lin,co))]:
        parts.append(score(data,model,role,42))
    p=pd.concat(parts);p.to_csv(ROOT/'utility_hindcast_foldproof.csv.gz',index=False)
    cols=['mse','dynamic','gate','positive_gain','negative_cost','wrong_sign']
    p.groupby(['role','arm','re','file'])[cols].mean().groupby(['role','arm','re']).mean().groupby(['role','arm']).mean().to_csv(ROOT/'utility_hindcast_foldproof_summary.csv')


if __name__=='__main__':main()
