"""Same-budget symmetric Monte Carlo point readout from a frozen conditional flow."""
import pandas as pd
import numpy as np
from budget_lib import HERE,WidthVelocity,torch,restored,draw
from budget_scores import generator
from budget_summary import calc
from fit_state import device,load_split
from common import load
from evaluate import metrics
from point import Local,ROOT as JOINT
from law import Law

@torch.inference_mode()
def run():
    import json
    width=json.loads((HERE/'budget_freeze.json').read_text())['width']
    a=restored('correlated',width,'full',4800)
    b=WidthVelocity(width).cuda().eval()
    b.load_state_dict(torch.load(HERE/f'budget_correlated_{width}_full_seed43_4800.pt',map_location='cuda')['weights'])
    law=Law('separable')
    diff=Local('difference').cuda().eval()
    diff.load_state_dict(torch.load(JOINT/'difference.pt',map_location='cuda')['weights'])
    rows=[];frames=[]
    def score(meta,training,sampling,tag,sample,v,y):
        met,lead=metrics(sample,y,v)
        for r,items,curve in zip(meta,torch.stack(list(met.values()),1).cpu().numpy(),lead.cpu().numpy()):
            rows.append(dict(**r,training=training,sampling=sampling,readout=tag,**dict(zip(met,items))))
            frames.extend(dict(**r,training=training,sampling=sampling,readout=tag,lead=i+1,mse=val) for i,val in enumerate(curve))
    for role in ['source_selection','development','historical']:
        data=load(role)
        raw=load_split(role)
        assert raw['rows']==data['rows']
        for j in range(0,len(data['rows']),2):
            sl=slice(j,j+2)
            z,v,e=[data[k][sl].cuda() for k in ('z','base','e')]
            y=v+e
            meta=[dict(role=role,**r) for r in data['rows'][sl]]
            for tag,samp in [('direct',v),('difference',v+diff(z)),('native',raw['b'][sl].cuda()),
                             ('simple',raw['simple'][sl].cuda()),('linear',raw['linear'][sl].cuda())]:
                score(meta,0,0,tag,samp,v,y)
            s=law.scale(z)
            for ri in range(8):
                noise=law.sample(s,32,generator(552018+j*100+ri))
                for seed,net in [(42,a),(43,b)]:
                    iid=draw(net,z,s,noise,4)
                    negative=draw(net,z,s,-noise[:16],4)
                    anti=(iid[:16].mean(0)+negative.mean(0))*.5
                    score(meta,seed,ri,'antithetic',v+anti,v,y)
                    score(meta,seed,ri,'iid',v+iid.mean(0),v,y)
        print(role,flush=True)
    w=pd.DataFrame(rows)
    w.to_csv(HERE/'budget_point_windows.csv.gz',index=False)
    pd.DataFrame(frames).to_csv(HERE/'budget_point_leads.csv.gz',index=False)
    pairs=[]
    for role,t in w.groupby('role'):
        t=t.groupby(['training','readout','file']).mean(numeric_only=True)
        for seed in (42,43):
            for metric in ['mse','within','mean_field','first','early','late','lag1','lag4','pred_fluct','fluct_corr']:
                for tag in ('iid','antithetic'):
                    for ref in ['native','simple','linear','direct','difference','iid']:
                        if ref==tag:continue
                        pairs.append(dict(role=role,training=seed,metric=metric,readout=tag,reference=ref,
                            **calc(t.loc[(seed if ref=='iid' else 0,ref),metric],t.loc[(seed,tag),metric])))
    pd.DataFrame(pairs).to_csv(HERE/'budget_point_pairs.csv',index=False)
if __name__=='__main__':
    device()
    run()
