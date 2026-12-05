"""Check direction, spatial localization and fluctuation attenuation of the frozen source clock."""
import numpy as np
import pandas as pd
import torch
from local_data import HERE,VAL,device
from issue_phase import PhaseIssue
from issued import bundle
from physical_metrics import rows as make_rows
from time_clock import resample_time


@torch.inference_mode()
def run():
    device();models={m:PhaseIssue(m) for m in ('direct','time','time_history','warp')};out=[];state=[]
    for role in VAL:
        pack=bundle(role)
        for i in range(0,len(pack['rows']),5):
            sl=slice(i,i+5);x,z,y=[a[sl].cuda() for a in pack['data']];c=models['time'].center(x,z)
            hc=models['time_history'].center(x,z)
            meta=[dict(**m,role=role) for m in pack['rows'][sl]]
            p,a,_,dt=models['time'].model(x,z,c,True)
            def at(s):
                return resample_time(x,c,s)+a
            obs=dt+torch.arange(1,21,device=x.device).view(1,1,20,1,1)
            assert obs.diff(dim=2).min()>.34
            risk={'time':p,'direct':models['direct'].from_center(x,z,c),
                  'warp':models['warp'].from_center(x,z,c),
                  'time_history':models['time_history'].from_center(x,z,hc),
                  'time_removed':c+a,'time_reversed':at(-dt),
                  'time_symmetric':.5*(at(dt)+at(-dt)),
                  'time_mislocated':at(dt.roll((16,32),(-2,-1))),
                  'time_global':at(dt.mean((-2,-1),keepdim=True).expand_as(dt))}
            for k,pred in risk.items():
                out.extend(make_rows(meta,k,pred,y,c))
            vals=torch.stack([dt.mean((-2,-1)),dt.square().mean((-2,-1)),
                         dt.std((-2,-1)),((obs<=0)|(obs>=20)).float().mean((-2,-1))],-1).cpu().numpy()
            for m,row in zip(meta,vals):
                state.extend(dict(**m,component=j,lead=t+1,signed_shift=row[j,t,0],
                                  shift2=row[j,t,1],spatial_sd=row[j,t,2],edge_fraction=row[j,t,3])
                             for j in range(2) for t in range(20))
    pd.DataFrame(out).to_csv(HERE/'time_interventions.csv.gz',index=False)
    pd.DataFrame(state).to_csv(HERE/'clock_by_lead.csv.gz',index=False)

if __name__=='__main__':
    run()
