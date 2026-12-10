"""Same held source X,H,Y with independently changed q and support semantics, without retraining."""
import json
import numpy as np,pandas as pd
from paths import HERE
from data_src import prepare
from issue_signed import load_net
from fit_state import device
from operator_net import torch

@torch.no_grad()
def main():
    device();va=prepare('source_selection');meta=pd.DataFrame(va['rows']);models={'signed':load_net('signed_42_1800','e2_freeze.json'),'proxy_signed':load_net('proxy_signed_42_1200','a2_freeze.json')};rows=[]
    for kind,(x,q,y,h) in va['views'].items():
        m=x.mean(2,keepdim=True);amp=(x-m).square().flatten(1).mean(1).clamp_min(1e-12).log().numpy();js=[]
        for i,r in meta.iterrows():
            valid=np.flatnonzero(((meta.file!=r.file)&(meta.re==r.re)).to_numpy());js.append(valid[abs(amp[valid]-amp[i]).argmin()])
        issued=q-m;foreign=(q[js]-m[js]).flip(2);phase=m+foreign*(issued.square().mean(2,keepdim=True)/(foreign.square().mean(2,keepdim=True)+1e-20)).sqrt()
        for i in range(0,len(x),5):
            sl=slice(i,i+5);a,b,c,d,wrong=[v[sl].cuda() for v in (x,q,y,h,phase)]
            for tag,model in models.items():
                for action in ['as_issued','phase_replaced_q','remove_q','misassociate_support','square_support']:
                    model.arm=tag
                    if action=='misassociate_support':model.arm=tag.replace('signed','mispair')
                    elif action=='square_support':model.arm=tag.replace('signed','square')
                    ref=wrong if action=='phase_replaced_q' else d if action=='remove_q' else b
                    v,center,field,w,state=model(a,ref,d,True);z=torch.stack([(v-c).square().flatten(1).mean(1),w.flatten(1).mean(1),field.square().flatten(1).mean(1),((c-center)*field).flatten(1).mean(1)],1).cpu().tolist()
                    for r,vals in zip(va['rows'][sl],z):rows.append(dict(**r,kind=kind,arm=tag,action=action,mse=vals[0],trust=vals[1],energy=vals[2],alignment=vals[3]))
                model.arm=tag
    data=pd.DataFrame(rows);data.to_csv(HERE/'support_intervention_windows.csv.gz',index=False);data.groupby(['kind','arm','action','file']).mean(numeric_only=True).groupby(level=[0,1,2]).mean().to_csv(HERE/'support_intervention.csv')
if __name__=='__main__':main()
