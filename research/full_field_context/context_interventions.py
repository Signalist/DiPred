"""Change only the full-field input on real windows. Weights and local path stay fixed."""
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from common import load,ROLES,UNIT
from context_net import ROOT,saved
from evaluate_context import subset
from fit_state import device

@torch.inference_mode()
def main():
    device()
    models={t:saved(t,'G',42) for t in ('nonzero','last','risk')}
    records=[]
    for role in ROLES:
        data=load(role)
        idx=subset(data,role)
        rows=pd.DataFrame([data['rows'][i] for i in idx])
        z=data['z'][idx].cuda()
        e=data['e'][idx].cuda()
        hist=z[:,2:42]
        rms=(hist.square().mean((1,2,3)).sqrt()*UNIT).cpu().numpy()
        ids=np.arange(len(idx))
        same=rows.groupby('file').apply(lambda g:pd.Series(np.roll(g.index,-1),index=g.index)).droplevel(0).sort_index().to_numpy()
        distance=np.abs(rms[:,None]-rms[None])
        distance[rows.file.to_numpy()[:,None]==rows.file.to_numpy()[None]]=np.inf
        other=distance.argmin(1)
        for sub in np.array_split(ids,(len(ids)+7)//8):
            source=z[sub]
            ctx=source[:,:42]
            variants={'correct':ctx,'same_file_next_origin':z[same[sub],:42],'other_file_nearest_rms':z[other[sub],:42]}
            for intervention,input_field in variants.items():
                for task,net in models.items():
                    d=net(source,input_field)
                    target=e[sub]
                    if task=='risk':
                        d=UNIT*F.softplus(d/UNIT)
                        target=target.abs()
                    for area,region in [('full',slice(None)),('x_left',slice(0,16)),('x_middle',slice(16,48)),('x_right',slice(48,64))]:
                        act,truth=d[...,region],target[...,region]
                        vals=torch.stack([(truth-act).square().mean((1,2,3,4)),(truth*act).mean((1,2,3,4)),act.square().mean((1,2,3,4))],1).cpu().numpy()
                        for i,(m,dot,power) in zip(sub,vals):
                            records.append(dict(split=role,**rows.iloc[i].to_dict(),task=task,area=area,intervention=intervention,rms=rms[i],mse=m,dot=dot,power=power))
    pd.DataFrame(records).to_csv(ROOT/'context_interventions.csv.gz',index=False)
if __name__=='__main__':main()
