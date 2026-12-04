"""Cross the origin of the transported state with re-fitted train-only coefficients."""
import pandas as pd
import torch
from fit_state import device
from modes import ROOT,Readout,physical
from driven import motion_context,SPEEDS
from prepare import CACHE,ROLES
from transport import warp


@torch.inference_mode()
def main():
    device()
    ck=torch.load(ROOT/'pixel_full_42.pt')
    head=Readout().cuda().eval()
    head.load_state_dict(ck['model'])
    speed_set=torch.tensor(SPEEDS,device='cuda')
    ages=torch.arange(7,3,-1,device='cuda')
    moments=[]
    for role in ROLES:
        data=torch.load(CACHE/(role+'.pt'))
        for i in range(0,len(data['rows']),10):
            sl=slice(i,i+10)
            r=data['rows'][sl]
            px=data['pixel_features'][sl].cuda()
            estimate=physical(head(px/ck['scale']),None)
            speed=speed_set[motion_context(px)[:,:8].argmax(-1)]
            truth=(data['truth'][sl]-data['direct'][sl]).cuda()
            for t in range(11,20):
                for name,state in [('true_previous',truth),('learned_previous',estimate)]:
                    prev=state[:,:,t-7:t-3].transpose(1,2)
                    for policy,vel in [('stationary',torch.zeros_like(speed)),('history_speed',speed)]:
                        carrier=warp(prev,vel[:,None]*ages).flatten(2).double()
                        gram=(carrier @ carrier.transpose(1,2))/carrier.size(-1)
                        for label,e in [('after_direct',truth[:,:,t]),('after_source',truth[:,:,t]-estimate[:,:,t])]:
                            y=e.flatten(1).double()
                            cross=(carrier@y.unsqueeze(2)).squeeze(2)/carrier.size(-1)
                            norm=y.square().mean(1)
                            vals=torch.cat((gram.flatten(1),cross,norm[:,None]),1).cpu().numpy()
                            for row,v in zip(r,vals):
                                moments.append(dict(split=role,**row,lead=t+1,state=name,policy=policy,target=label,
                                    **dict(zip(['g'+str(k) for k in range(16)]+['c'+str(k) for k in range(4)]+['mse'],v))))
        print(role,flush=True)
    df=pd.DataFrame(moments)
    scores=[]
    weights=[]
    g=['g'+str(k) for k in range(16)]
    c=['c'+str(k) for k in range(4)]
    import numpy as np
    for key,p in df.groupby(['state','policy','target']):
        tr=p.query("split=='fit'").groupby('file')[g+c].mean().mean()
        gram=tr[g].to_numpy().reshape(4,4)
        coef=np.linalg.solve(gram+np.eye(4)*np.trace(gram)*.001/4,tr[c].to_numpy())
        weights.append(dict(state=key[0],policy=key[1],target=key[2],**dict(zip(['lag7','lag6','lag5','lag4'],coef))))
        q=p.drop(columns=g+c).copy()
        q['alignment']=2*(p[c].to_numpy()@coef)
        q['energy']=np.einsum('i,nij,j->n',coef,p[g].to_numpy().reshape(-1,4,4),coef)
        q['saved']=q.alignment-q.energy
        scores.append(q)
    # Deliberately transfer true-state weights to predicted inputs as a separate
    # distribution-shift diagnostic, after the matched re-fit above.
    for row in weights:
        if row['state']!='true_previous':
            continue
        p=df[(df.state=='learned_previous')&(df.policy==row['policy'])&(df.target==row['target'])]
        coef=np.array([row[k] for k in ['lag7','lag6','lag5','lag4']])
        q=p.drop(columns=g+c).copy()
        q['state']='learned_with_true_weights'
        q['alignment']=2*(p[c].to_numpy()@coef)
        q['energy']=np.einsum('i,nij,j->n',coef,p[g].to_numpy().reshape(-1,4,4),coef)
        q['saved']=q.alignment-q.energy
        scores.append(q)
    pd.concat(scores).to_csv(ROOT/'carrier_scores.csv.gz',index=False)
    pd.DataFrame(weights).to_csv(ROOT/'carrier_coefficients.csv',index=False)

if __name__=='__main__':
    main()
