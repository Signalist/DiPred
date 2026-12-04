"""Offline one-step reissues dissect each original 20-frame residual increment.

All counterfactual histories, including actual future frames, are confined here.
The empirical first-lead predictor is a reference, not the unknown PDE operator.
"""
import pandas as pd
import torch
from fit_state import load_split,device,restored,WEIGHTS
from state_data import Native,acquire,UNIT,unpack
from prepare import ROLES,CACHE
from modes import ROOT

@torch.inference_mode()
def main():
    device()
    net=Native()
    models={name:restored(key,42) for name,key in [('direct','direct_long'),('simple','simple_fit')]}
    stats=torch.load(WEIGHTS/'normalization.pt',map_location='cuda')
    def issue(history,arms):
        b,raw,_,calls=acquire(net,history)
        assert calls==4*len(history)
        f=(raw-stats['mean'])/stats['scale']
        result={}
        for arm in arms:
            pred=b if arm=='native' else b+UNIT*unpack(models[arm](f)[0])
            result[arm]=pred[:,:,0]
        return result,calls
    inner=lambda a,b:(a*b).mean((1,2,3))
    for role in ROLES[1:]:
        raw=load_split(role)
        prepared=torch.load(CACHE/(role+'.pt'))
        calls=0
        rows=[]
        for i in range(0,len(raw['rows']),4):
            sl=slice(i,i+4)
            x=raw['x'][sl].cuda()
            y=raw['y'][sl].cuda()
            arms=('native','simple','direct')
            # Generate the original joint forecast at exactly this batch size.
            native,f,_,count=acquire(net,x)
            calls+=count
            f=(f-stats['mean'])/stats['scale']
            issued={a:native if a=='native' else native+UNIT*unpack(models[a](f)[0]) for a in arms}
            for a in arms:
                torch.testing.assert_close(issued[a],prepared[a][sl].cuda(),rtol=0,atol=2e-7)
            sums={a:[torch.zeros_like(x[:,:,0]) for _ in range(3)] for a in arms}
            for t in range(20):
                prev=y[:,:,t-1] if t else x[:,:,-1]
                if t:
                    observed=torch.cat((x[:,:,t:],y[:,:,:t]),2).contiguous()
                    truth_step,count=issue(observed,arms)
                    calls+=count
                for a in arms:
                    original=issued[a]
                    if t:
                        proxy=torch.cat((x[:,:,t:],original[:,:,:t]),2).contiguous()
                        reissued,count=issue(proxy,[a])
                        calls+=count
                        w,z=reissued[a],truth_step[a]
                        last=original[:,:,t-1]
                    else:
                        w=z=original[:,:,0]
                        last=x[:,:,-1]
                    measured=y[:,:,t]
                    pred=original[:,:,t]
                    err=measured-pred
                    increment=err-(prev-last)
                    pieces=[measured-z,(z-prev)-(w-last),w-pred]
                    names=['true_prefix_error','history_increment_change','joint_reissue_difference']
                    torch.testing.assert_close(sum(pieces),increment,rtol=.0001,atol=2e-7)
                    for total,new in zip(sums[a],pieces):
                        total.add_(new)
                    torch.testing.assert_close(sum(sums[a]),err,rtol=.0001,atol=2e-6)
                    m=dict(mse=inner(err,err),inc_mse=inner(increment,increment),persistence_mse=inner(measured-prev,measured-prev))
                    for name,increment_piece,total in zip(names,pieces,sums[a]):
                        m[name+'_power']=inner(increment_piece,increment_piece)
                        m[name+'_inc_credit']=inner(increment_piece,increment)
                        m[name+'_cumulative_credit']=inner(total,err)
                        m[name+'_cumulative_power']=inner(total,total)
                    vals=torch.stack(list(m.values()),1).cpu().numpy()
                    for r,v in zip(raw['rows'][sl],vals):
                        rows.append(dict(split=role,**r,base=a,lead=t+1,**dict(zip(m,v))))
        pd.DataFrame(rows).to_csv(ROOT/('reissue_'+role+'.csv.gz'),index=False)
        print(role,'windows',len(raw['rows']),'offline denoises',calls,flush=True)

if __name__=='__main__':
    main()
