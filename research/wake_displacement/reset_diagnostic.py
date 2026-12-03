"""Oracle-history diagnosis only; never imported by forecast.py."""
import pandas as pd
import torch
from state_data import Native
from rollout200 import inputs
from geometry import ROOT,ROLES

@torch.inference_mode()
def main():
    native=Native()
    events=[]
    for role in ROLES[1:]:
        rows,arr=inputs(role)
        ids=[i for i,r in enumerate(rows) if r['origin']==0]
        measured=arr[ids].cuda()
        for win in [1,5,10]:
            start=(win-1)*20
            h=measured[:,:,start:start+20].contiguous()
            oneblock=native(h)
            inj=torch.zeros_like(h[:,:,-1])
            feedback=inj.clone()
            for j in range(20):
                t=start+j
                ht=measured[:,:,t:t+20].contiguous()
                nxt=measured[:,:,t+20]
                teacher=native(ht)[:,:,0]
                free=teacher if j==0 else native(h)[:,:,0]
                teacher_step=teacher-ht[:,:,-1]
                free_step=free-h[:,:,-1]
                true_step=nxt-ht[:,:,-1]
                injection=teacher-nxt
                inj+=injection
                feedback+=free_step-teacher_step
                err=free-nxt
                torch.testing.assert_close(inj+feedback,err,rtol=1e-4,atol=1.5e-6)
                def inner(x,y):return (x*y).mean((1,2,3))
                metrics=dict(block_mse=inner(oneblock[:,:,j]-nxt,oneblock[:,:,j]-nxt),free_mse=inner(err,err),
                    teacher_mse=inner(injection,injection),injection_credit=inner(inj,err),
                    history_credit=inner(feedback,err),injection_sum_energy=inner(inj,inj),
                    history_sum_energy=inner(feedback,feedback),teacher_step_energy=inner(teacher_step,teacher_step),
                    true_step_energy=inner(true_step,true_step),teacher_step_dot=inner(teacher_step,true_step))
                values=torch.stack(list(metrics.values()),-1).cpu().numpy()
                for i,v in zip(ids,values):
                    events.append(dict(split=role,file=rows[i]['file'],re=rows[i]['re'],origin=0,window=win,
                                       lead=j+1,**dict(zip(metrics,v))))
                h=torch.cat((h[:,:,1:],free[:,:,None]),2).contiguous()
        print(role,flush=True)
    pd.DataFrame(events).to_csv(ROOT/'stride/reset_diagnostic.csv.gz',index=False)
if __name__=='__main__':main()
