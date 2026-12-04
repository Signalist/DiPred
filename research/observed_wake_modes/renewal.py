"""Measure how spatial support changes using strictly earlier oracle observations."""
import pandas as pd
import torch
from state_data import UNIT
from fit_state import load_split,device
from modes import ROOT, basis_from, coefficients, flatten_time
from prepare import CACHE,ROLES


def orthogonal(rows):
    gram=rows.double() @ rows.double().transpose(1,2)
    values,vectors=torch.linalg.eigh(gram)
    valid=values>values[:,-1:].clamp_min(1e-25)*1e-9
    return ((vectors.transpose(1,2)@rows.double()) * (valid/values.clamp_min(1e-25).sqrt()).unsqueeze(2)).float()


@torch.inference_mode()
def main():
    device()
    for role in ROLES[1:]:
        data=torch.load(CACHE/(role+'.pt'))
        x=load_split(role)['x'].cuda()
        b,y,d,s=[data[k].cuda() for k in ('native','truth','direct','simple')]
        observed=data['history_basis'].cuda()
        forecast=data['native_basis'].cuda()
        rows=[]
        for t in range(20):
            true_prefix=torch.cat((x,y[:,:,:t]),2)[:,:,-20:]
            native_prefix=torch.cat((x,b[:,:,:t]),2)[:,:,-20:]
            recent=basis_from(true_prefix)
            legal=basis_from(native_prefix)
            for base_name,base in [('native',b),('simple',s),('direct',d)]:
                error=y-base
                e=error[:,:,t:t+1]
                bases=dict(observed=observed,forecast=forecast,updated_native=legal,recent_true_velocity=recent)
                for lag in (1,4,8):
                    end=t-lag+1
                    if end>=4:
                        lo=end-4
                        bases['true_error_lag'+str(lag)]=orthogonal(flatten_time(error[:,:,lo:end]))
                if t>=4:
                    bases['estimated_error_lag1']=orthogonal(flatten_time((d-b)[:,:,t-4:t]))
                norm=e.square().mean((1,2,3,4))
                for name,q in bases.items():
                    saved=coefficients(e,q).square().sum(1).squeeze(-1)
                    for key,n,v in zip(data['rows'],norm.cpu().tolist(),saved.cpu().tolist()):
                        rows.append(dict(split=role,**key,base=base_name,lead=t+1,basis=name,mse=n,saved=v))
        pd.DataFrame(rows).to_csv(ROOT/f'renewal_{role}.csv.gz',index=False)
        print(role,len(rows),flush=True)

if __name__=='__main__':
    main()
